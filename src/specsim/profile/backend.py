"""Backends the collector drives: a real vLLM, and a fake one for testing on a laptop.

D-007 deferred the collectors because "writing them untested would produce exactly the
TODO-style placeholder the spec forbids". That objection is answered by architecture
rather than by waiting: everything that can be tested without a GPU is behind
:class:`FakeBackend`, and the part that genuinely cannot be -- talking to vLLM -- is
squeezed into one method.

**The measurement trick.** Hitting an exact ``(batched_tokens, kv_tokens)`` operating
point is the hard part of profiling a continuously-batched engine, because the scheduler
decides batch composition, not you. Poking at ``ModelRunner`` internals would give exact
control and break on the next vLLM release. Instead :class:`VllmBackend` uses only
``LLM.generate`` and takes a difference:

    N identical prompts of length P, max_tokens=1   -> t1  (prefill + one decode)
    N identical prompts of length P, max_tokens=T   -> tT  (prefill + T decodes)

    decode step time at batch N = (tT - t1) / (T - 1)

Identical prompts arriving together means vLLM schedules them as one batch of exactly N,
so the composition is controlled without asking the scheduler anything. The subtraction
cancels prefill. Warm up the sampler separately before timing. Using the public API helps this
survive vLLM point releases -- which matters because
:data:`specsim.constants.PER_STEP_OVERHEAD_S` is a per-version engine property.

Prefix caching must be OFF for this to hold: identical prompts would otherwise share
blocks and the second request's prefill would vanish.
"""

from __future__ import annotations

import statistics
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class StepTiming:
    """Timing for one operating point."""

    median_s: float
    p10_s: float
    p90_s: float
    n_steps: int

    @classmethod
    def from_samples(cls, samples: Sequence[float], n_steps: int) -> StepTiming:
        if not samples:
            raise ValueError("no timing samples")
        ordered = sorted(samples)
        return cls(
            median_s=statistics.median(ordered),
            p10_s=ordered[max(0, int(0.10 * (len(ordered) - 1)))],
            p90_s=ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
            n_steps=n_steps,
        )


@runtime_checkable
class Backend(Protocol):
    """What the collector needs from an inference engine."""

    max_num_seqs: int
    max_num_batched_tokens: int
    gpu_memory_utilization: float
    tp_size: int

    @property
    def vllm_version(self) -> str: ...

    @property
    def kv_dtype(self) -> str:
        """The KV cache dtype this engine is actually running.

        An engine is built with one KV dtype and keeps it for its lifetime, so the
        collector must not record a point under any other. fp8 halves the bytes per
        token, which roughly doubles both the KV capacity and c_kv -- mislabelling a
        point is not a cosmetic error.
        """
        ...

    @property
    def num_gpu_blocks(self) -> int:
        """KV blocks vLLM reports at startup. Nets out the activation term."""
        ...

    def time_decode_step(self, *, batch: int, prompt_len: int, gen_tokens: int) -> StepTiming:
        """Median decode step time for a lockstep batch of ``batch`` sequences."""
        ...

    def time_prefill_step(self, *, chunk_tokens: int, prefix_len: int) -> StepTiming:
        """Median step time for a prefill chunk of ``chunk_tokens``."""
        ...

    def close(self) -> None: ...


# ---------------------------------------------------------------------------------------
# Fake backend -- the one that runs in CI
# ---------------------------------------------------------------------------------------


def _jitter(seed: int) -> float:
    """Deterministic pseudo-noise in roughly [-1, 1].

    Deterministic rather than random so a failing test reproduces exactly. A real GPU's
    step-time noise is not this well-behaved, which is the point: the fake is for testing
    the *pipeline*, never for standing in for a measurement.
    """
    x = (seed * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
    x ^= x >> 33
    return ((x % 20_000) / 10_000.0) - 1.0


@dataclass
class FakeBackend:
    """Synthesises step times from known ground-truth coefficients.

    Because the truth is chosen here, a test can assert that
    :func:`specsim.profile.fit.fit_linear_step_model` *recovers* it. That is a real test
    of the fit; comparing the fit against specsim's own prediction would only prove the
    two agree with each other.
    """

    c_fixed: float = 5.886e-03
    c_kv: float = 3.926e-08
    c_compute: float = 2.101e-05
    noise_rel: float = 0.01
    kv_cache_dtype: str = "bf16"
    correlated_noise: bool = False
    """Add a slow drift shared between measurements taken close together in time.

    ``False`` gives IID per-sample jitter -- the assumption the standard errors in
    :mod:`specsim.profile.fit` are derived under, and the right regime for checking the
    fit math is correct.

    ``True`` adds a random walk on top: each operating point inherits the previous
    point's offset plus a small step, so consecutive measurements share thermal state the
    way a real sweep does. This is genuine autocorrelation, not merely reproducible noise,
    and it is what makes the reported intervals optimistic -- the same approximation D-002
    records for CI propagation, arriving by a different route.
    """
    drift_step_rel: float = 0.004
    """Per-point random-walk step for :attr:`correlated_noise`, as a fraction of the
    step time. About 0.4% per point, wandering a few percent over a full grid."""
    max_num_seqs: int = 256
    max_num_batched_tokens: int = 8192
    gpu_memory_utilization: float = 0.90
    tp_size: int = 1
    reported_gpu_blocks: int = 27_000
    version: str = "fake-0.27.1"
    seed: int = 0
    """Shifts the noise stream. Independent values give independent synthetic sweeps,
    which is what lets a test measure interval *coverage* over many fits rather than
    asserting a single 90% interval covers -- an event that is supposed to fail
    one time in ten."""
    calls: list[tuple[int, int]] = field(default_factory=list)
    _tick: int = 0
    _drift: float = 0.0

    @property
    def vllm_version(self) -> str:
        return self.version

    @property
    def kv_dtype(self) -> str:
        return self.kv_cache_dtype

    @property
    def num_gpu_blocks(self) -> int:
        return self.reported_gpu_blocks

    def _truth(self, batched: int, kv: int) -> float:
        return self.c_fixed + self.c_kv * kv + self.c_compute * batched

    def _timing(self, batched: int, kv: int, n_steps: int) -> StepTiming:
        self.calls.append((batched, kv))
        base = self._truth(batched, kv)
        n = min(n_steps, 64)
        base_seed = self.seed * 104_729

        if self.correlated_noise:
            # Random walk: this point starts where the last one left off. Nearby points
            # therefore share most of their offset, which is what thermal drift does and
            # what a per-point independent hash does not.
            self._drift += self.drift_step_rel * _jitter(base_seed + self._tick * 31_337)
        offset = self._drift

        seeds = [base_seed + self._tick * 7_919 + i for i in range(n)]
        self._tick += 1
        samples = [base * (1.0 + offset + self.noise_rel * _jitter(s)) for s in seeds]
        return StepTiming.from_samples(samples, n_steps)

    def time_decode_step(self, *, batch: int, prompt_len: int, gen_tokens: int) -> StepTiming:
        kv = batch * (prompt_len + gen_tokens // 2)
        return self._timing(batch, kv, gen_tokens)

    def time_prefill_step(self, *, chunk_tokens: int, prefix_len: int) -> StepTiming:
        return self._timing(chunk_tokens, prefix_len, 32)

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------------------
# Real backend -- cannot be exercised without a GPU
# ---------------------------------------------------------------------------------------


VLLM_KV_CACHE_DTYPE = {
    # specsim spells dtypes the short way ("bf16"); vLLM's CacheConfig.cache_dtype is a
    # pydantic Literal that accepts "bfloat16"/"float16"/"fp8"/"auto" and rejects "bf16"
    # outright. Passing specsim's own vocabulary straight through cost a launch, so the
    # translation is explicit and total rather than incidental.
    "bf16": "bfloat16",
    "bfloat16": "bfloat16",
    "fp16": "float16",
    "float16": "float16",
    "fp8": "fp8",
    "fp8_e4m3": "fp8_e4m3",
    "fp8_e5m2": "fp8_e5m2",
    "auto": "auto",
}
"""specsim KV dtype name -> the string vLLM's CacheConfig will accept."""


class VllmBackend:
    """Drives a real vLLM through its public ``LLM`` API.

    .. warning::
       Every method here needs CUDA and cannot run in specsim's test suite. It is kept
       deliberately thin -- two ``generate`` calls and a subtraction -- so that the
       untestable surface is as small as the job allows. The grid, the ordering, the
       budget guard, the DB and the fit are all exercised against
       :class:`FakeBackend` instead.
    """

    def __init__(
        self,
        model: str,
        *,
        tp_size: int = 1,
        kv_dtype: str = "auto",
        dtype: str = "bfloat16",
        max_num_seqs: int = 256,
        max_num_batched_tokens: int = 8192,
        gpu_memory_utilization: float = 0.90,
        seed: int = 0,
    ) -> None:
        from vllm import LLM  # imported here: specsim must stay importable without CUDA

        try:
            vllm_kv_dtype = VLLM_KV_CACHE_DTYPE[kv_dtype]
        except KeyError:
            raise ValueError(
                f"no vLLM cache_dtype mapping for {kv_dtype!r}; known: "
                f"{', '.join(sorted(VLLM_KV_CACHE_DTYPE))}. Add it to "
                "VLLM_KV_CACHE_DTYPE rather than passing the name through, which vLLM "
                "rejects with a pydantic literal error."
            ) from None

        self._llm = LLM(
            model=model,
            tensor_parallel_size=tp_size,
            kv_cache_dtype=vllm_kv_dtype,
            dtype=dtype,
            max_num_seqs=max_num_seqs,
            max_num_batched_tokens=max_num_batched_tokens,
            gpu_memory_utilization=gpu_memory_utilization,
            # Prefix caching would let identical prompts share blocks, collapsing the
            # prefill this method depends on subtracting.
            enable_prefix_caching=False,
            seed=seed,
        )
        self._token_id = 1000  # arbitrary in-vocabulary id; content is irrelevant to timing
        self.max_num_seqs = max_num_seqs
        self.max_num_batched_tokens = max_num_batched_tokens
        self.gpu_memory_utilization = gpu_memory_utilization
        self.tp_size = tp_size
        self._warmed_up = False
        # Keep specsim's own spelling, not vLLM's: this is what lands in the DB, and the
        # DB should speak one vocabulary. "auto" resolves to the model dtype, bf16 here.
        self._kv_dtype = "bf16" if kv_dtype == "auto" else kv_dtype

    @property
    def vllm_version(self) -> str:
        import vllm

        return str(vllm.__version__)

    @property
    def kv_dtype(self) -> str:
        return self._kv_dtype

    @property
    def num_gpu_blocks(self) -> int:
        """Read vLLM's own KV block count rather than recomputing it.

        The attribute path has moved between vLLM versions, so try the known locations
        and fail loudly rather than silently reporting a zero that would poison the
        activation fit.
        """
        for path in (
            # v0.27.1 sets this in EngineCore._initialize_kv_caches as
            # vllm_config.cache_config.num_gpu_blocks. With the MP engine that assignment
            # happens in the EngineCore process, so the parent's copy may stay None --
            # which is why this fails loudly instead of returning a plausible zero.
            ("llm_engine", "vllm_config", "cache_config", "num_gpu_blocks"),
            ("llm_engine", "cache_config", "num_gpu_blocks"),
            ("llm_engine", "model_executor", "cache_config", "num_gpu_blocks"),
        ):
            obj: object = self._llm
            for attr in path:
                obj = getattr(obj, attr, None)
                if obj is None:
                    break
            if isinstance(obj, int) and obj > 0:
                return obj
        raise RuntimeError(
            "could not read num_gpu_blocks from this vLLM build. The attribute path "
            "changed; find it and add it above rather than defaulting, because a wrong "
            "block count silently corrupts the activation fit."
        )

    def _generate_seconds(self, *, batch: int, prompt_len: int, max_tokens: int) -> float:
        from vllm import SamplingParams

        prompts = [{"prompt_token_ids": [self._token_id] * prompt_len} for _ in range(batch)]
        params = SamplingParams(
            max_tokens=max_tokens,
            min_tokens=max_tokens,  # forbid early EOS, or the batch shrinks mid-measurement
            temperature=0.0,
            ignore_eos=True,
        )
        start = time.perf_counter()
        self._llm.generate(prompts, params, use_tqdm=False)
        return time.perf_counter() - start

    kv_capacity_tokens: int | None = None
    """Capacity the collector believes this GPU has, for the single-wave guard.

    Supplied from outside rather than read from vLLM: the engine's own block count lives
    behind an attribute path that moves between releases and, under the multiprocess
    engine, may not be visible from this process at all. A safety check that itself
    crashes is worse than no safety check, and on run 6 it cost a whole sweep.
    """

    def _require_single_wave(self, *, batch: int, kv_tokens: int) -> None:
        """Refuse a point vLLM would have to run in more than one wave.

        ``generate`` accepts any number of prompts and quietly runs them in waves when
        they do not all fit, so a too-large point returns a perfectly plausible number
        that describes a smaller batch than the caller asked for. There is no error to
        catch, which is why this has to be checked up front. ``collect`` filters these
        out already; this is the backstop that makes a filtering mistake loud.
        """
        if batch > self.max_num_seqs:
            raise RuntimeError(
                f"batch {batch} exceeds max_num_seqs {self.max_num_seqs}: vLLM would run "
                "this in waves and the result would describe a smaller batch."
            )
        capacity = self.kv_capacity_tokens
        if capacity is not None and kv_tokens > capacity:
            raise RuntimeError(
                f"point needs {kv_tokens:,} KV tokens but capacity is {capacity:,}. "
                "vLLM would schedule a subset and the measurement would be mislabelled."
            )

    def time_decode_step(self, *, batch: int, prompt_len: int, gen_tokens: int) -> StepTiming:
        if gen_tokens < 2:
            raise ValueError("gen_tokens must be at least 2 for the difference to isolate decode")
        self._require_single_wave(batch=batch, kv_tokens=batch * (prompt_len + gen_tokens))
        # First-call setup in t1 would bias the difference downward.
        if not self._warmed_up:
            self._generate_seconds(batch=1, prompt_len=128, max_tokens=2)
            self._warmed_up = True
        t1 = self._generate_seconds(batch=batch, prompt_len=prompt_len, max_tokens=1)
        tt = self._generate_seconds(batch=batch, prompt_len=prompt_len, max_tokens=gen_tokens)
        per_step = (tt - t1) / (gen_tokens - 1)
        if per_step <= 0:
            raise RuntimeError(
                f"non-positive decode step time ({per_step:.3e}s) at batch={batch}: the "
                "prefill subtraction failed. Check that prefix caching is disabled."
            )
        # One number per point, so the spread is reported as zero rather than invented.
        return StepTiming(median_s=per_step, p10_s=per_step, p90_s=per_step, n_steps=gen_tokens)

    def time_prefill_step(self, *, chunk_tokens: int, prefix_len: int) -> StepTiming:
        total = prefix_len + chunk_tokens
        t1 = self._generate_seconds(batch=1, prompt_len=total, max_tokens=1)
        t0 = self._generate_seconds(batch=1, prompt_len=max(1, prefix_len), max_tokens=1)
        delta = t1 - t0
        if delta <= 0:
            raise RuntimeError(
                f"non-positive prefill delta at chunk={chunk_tokens} prefix={prefix_len}"
            )
        return StepTiming(median_s=delta, p10_s=delta, p90_s=delta, n_steps=1)

    def close(self) -> None:
        del self._llm
