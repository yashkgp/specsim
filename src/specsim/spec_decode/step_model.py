"""The speculative-decoding step model, and the table that comes out of it.

One verification round costs::

    T_round(B, k) = k * t_draft(B)          # k sequential draft passes
                  + t_verify(B * (k+1))     # one target pass over a widened batch
                  + t_reject(B, k)          # rejection-sampling kernel
                  + t_overhead              # scheduler, sampling, Python

and emits ``E[tokens](k)`` tokens per sequence, so::

    TPOT(B, k) = T_round(B, k) / E[tokens](k)

Everything is an :class:`~specsim.types.Estimate`, and the denominator being uncertain
matters as much as the numerator -- which is why ``Estimate.__truediv__`` combines
relative intervals rather than treating ``E[tokens]`` as exact.

Why the optimal ``k`` falls with load
-------------------------------------
``t_verify`` is memory-bound at small ``B``: the pass pays to stream the weights whether
it verifies one token or thirty-two, so raising ``k`` is nearly free and large ``k`` wins.
As ``B`` grows, the token-linear term ``c_compute * B * (k+1)`` takes over and verification
cost becomes roughly proportional to ``k``, while ``E[tokens](k)`` grows sub-linearly
because each further draft position has lower cumulative acceptance. The two cross.

This is not a specsim discovery -- SpecDecode-Bench, SDSL, Nightjar and DSDE all cover it
(DECISIONS.md D-005). What specsim adds is turning it into
``num_speculative_tokens_per_batch_size``, which vLLM already accepts and gives no method
for filling in.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from specsim.cost.analytic import (
    LinearStepModel,
    eagle_draft_step_model,
    ngram_draft_time,
    per_step_overhead,
    rejection_sampler_time,
    target_step_model,
)
from specsim.cost.collectives import forward_pass_collective_time
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.types import DeployConfig, DeviceSpec, Estimate, ModelSpec

HEAD_STYLE_PROPOSERS = frozenset({"eagle3", "mtp"})
"""Proposers whose draft is a lightweight head sharing the target's memory.

Distinguished from ``draft`` because a separate draft model competes for KV blocks, which
is the only regime where specsim will claim speculative decoding goes net-negative.
"""


@dataclass(frozen=True)
class RoundBreakdown:
    """Where the time in one verification round goes."""

    batch_size: int
    k: int
    draft: Estimate
    verify: Estimate
    reject: Estimate
    overhead: Estimate
    expected_tokens: Estimate

    @property
    def total(self) -> Estimate:
        return self.draft + self.verify + self.reject + self.overhead

    @property
    def tpot(self) -> Estimate:
        """Time per output token per sequence."""
        return self.total / self.expected_tokens

    @property
    def verify_share(self) -> float:
        """Fraction of round time spent verifying.

        SpecDecode-Bench report that "verification by the target model dominates the
        execution"; this is the quantity that claim is about, so specsim exposes it
        directly rather than burying it.
        """
        return self.verify.mean / max(self.total.mean, 1e-12)

    def summary(self) -> str:
        ms = 1000.0
        return (
            f"B={self.batch_size} k={self.k}: "
            f"draft {self.draft.mean * ms:.2f} + verify {self.verify.mean * ms:.2f} "
            f"+ reject {self.reject.mean * ms:.3f} + overhead {self.overhead.mean * ms:.2f} "
            f"= {self.total.mean * ms:.2f} ms over {self.expected_tokens.mean:.2f} tokens "
            f"-> TPOT {self.tpot.mean * ms:.2f} ms (verify {self.verify_share * 100:.0f}%)"
        )


def baseline_step_time(
    target: LinearStepModel,
    batch_size: int,
    avg_kv_len: int,
    *,
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
) -> Estimate:
    """One ordinary decode step: every sequence emits exactly one token.

    Also the TPOT, since a sequence waits the whole step for its single token.
    """
    collectives = forward_pass_collective_time(
        model, device, cfg.tp_size, batch_size, cfg.dtype
    )
    return (
        target.forward_time(batch_size, batch_size * avg_kv_len)
        + collectives
        + per_step_overhead()
    )


def round_breakdown(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile,
    *,
    batch_size: int,
    avg_kv_len: int,
    k: int,
) -> RoundBreakdown:
    """Cost and yield of one verification round at draft length ``k``."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if k < 1:
        raise ValueError(f"k must be >= 1 for a verification round, got {k}")

    target = target_step_model(model, device, cfg)
    sum_kv = batch_size * avg_kv_len

    # One target pass over a batch widened to B*(k+1) candidate tokens. The KV read is
    # unchanged -- the same context is attended to either way -- which is precisely why
    # widening is cheap while the pass remains memory-bound.
    verify = target.forward_time(batch_size * (k + 1), sum_kv) + (
        forward_pass_collective_time(
            model, device, cfg.tp_size, batch_size * (k + 1), cfg.dtype
        )
    )

    if cfg.proposer == "ngram":
        # CPU-side suffix lookup: no GPU work, so what is charged is the scheduler
        # round-trip, and it does not scale with k the way a forward pass does.
        draft = ngram_draft_time(verify)
    elif cfg.proposer in HEAD_STYLE_PROPOSERS or cfg.proposer == "draft":
        head = eagle_draft_step_model(model, device, cfg)
        # k *sequential* passes -- the draft is autoregressive, so they cannot be batched
        # together. Each pass proposes one token per sequence.
        # Each draft pass pays its own collectives -- the head is one layer deep, so
        # two all-reduces per pass rather than 2 * num_layers. At small batch these are
        # latency-bound, which is part of why k sequential passes are not free even
        # though the head itself is small.
        single = head.forward_time(batch_size, sum_kv) + forward_pass_collective_time(
            model, device, cfg.tp_size, batch_size, cfg.dtype, num_layers=1
        )
        draft = single * float(k)
    else:
        raise ValueError(f"proposer {cfg.proposer!r} has no draft cost model")

    reject = rejection_sampler_time(batch_size * (k + 1), device)
    return RoundBreakdown(
        batch_size=batch_size,
        k=k,
        draft=draft,
        verify=verify,
        reject=reject,
        overhead=per_step_overhead(),
        expected_tokens=profile.expected_tokens(k),
    )


def speedup(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile,
    *,
    batch_size: int,
    avg_kv_len: int,
    k: int,
) -> Estimate:
    """Speculative TPOT improvement over plain decoding at this operating point.

    Above 1.0 speculation helps; below 1.0 it costs. Returned as an Estimate because a
    speedup of "1.05 +/- 0.15" is a materially different recommendation from "1.05 +/- 0.01"
    and collapsing that to a point would hide it.
    """
    target = target_step_model(model, device, cfg)
    base = baseline_step_time(
        target, batch_size, avg_kv_len, model=model, device=device, cfg=cfg
    )
    spec = round_breakdown(
        model, device, cfg, profile, batch_size=batch_size, avg_kv_len=avg_kv_len, k=k
    ).tpot
    return base / spec


def optimal_k(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile,
    *,
    batch_size: int,
    avg_kv_len: int,
    k_max: int = 8,
) -> tuple[int, Estimate]:
    """Best draft length at one operating point, and its speedup.

    Returns ``k = 0`` when no draft length beats plain decoding, meaning speculation
    should be switched off in this range -- which is what ``K=0`` expresses in vLLM's
    dynamic-SD table.
    """
    ceiling = min(k_max, profile.max_k)
    best_k = 0
    best = Estimate.exact(1.0)
    for k in range(1, ceiling + 1):
        s = speedup(
            model, device, cfg, profile,
            batch_size=batch_size, avg_kv_len=avg_kv_len, k=k,
        )
        if s.mean > best.mean:
            best_k, best = k, s
    return best_k, best


@dataclass(frozen=True)
class CurvePoint:
    """One row of the optimal-``k``-versus-load curve."""

    batch_size: int
    best_k: int
    speedup: Estimate
    verify_share: float


def optimal_k_curve(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile,
    *,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    avg_kv_len: int = 2048,
    k_max: int = 8,
) -> list[CurvePoint]:
    """The curve behind the emitted table: best ``k`` at each concurrency."""
    out: list[CurvePoint] = []
    for b in batch_sizes:
        k, s = optimal_k(
            model, device, cfg, profile,
            batch_size=b, avg_kv_len=avg_kv_len, k_max=k_max,
        )
        share = 0.0
        if k >= 1:
            share = round_breakdown(
                model, device, cfg, profile,
                batch_size=b, avg_kv_len=avg_kv_len, k=k,
            ).verify_share
        out.append(CurvePoint(batch_size=b, best_k=k, speedup=s, verify_share=share))
    return out


class Regime(Enum):
    """Why speculation stopped paying, when it does.

    The distinction is the whole of DECISIONS.md D-010. Published measurement shows
    head-style proposers staying net-positive to batch 128 on H100, so claiming a
    net-negative crossover for them would contradict the best available evidence. A
    *separate* draft model is different: its weights and KV cache come out of the target's
    budget, and that contention is a real path to net-negative.
    """

    COMPUTE_BOUND = "compute_bound"
    """Verify cost grew linearly in k until it outran the acceptance gain."""

    DRAFT_MEMORY_PRESSURE = "draft_memory_pressure"
    """A separate draft model's footprint cost more KV cache than speculation won back."""

    NO_CROSSOVER_IN_RANGE = "no_crossover_in_range"
    """Speculation still helps at every concurrency examined."""


@dataclass(frozen=True)
class CrossoverResult:
    """Where and why speculation stops being worth it."""

    regime: Regime
    batch_size: int | None
    """Concurrency at which the best ``k`` first drops to 0, or ``None`` if it never does."""
    k_collapses_at: int | None
    """Concurrency at which the best ``k`` first drops to 1 -- almost always the useful number."""
    curve: list[CurvePoint]

    @property
    def has_net_negative_crossover(self) -> bool:
        return self.batch_size is not None

    def describe(self) -> str:
        if self.regime is Regime.NO_CROSSOVER_IN_RANGE:
            tail = ""
            if self.k_collapses_at is not None:
                tail = f", but the best draft length drops to 1 at B={self.k_collapses_at}"
            return (
                "speculation still pays at every concurrency examined"
                f"{tail} -- lower k rather than switching off"
            )
        if self.regime is Regime.DRAFT_MEMORY_PRESSURE:
            return (
                f"turns net-negative at B={self.batch_size} because the separate draft "
                "model's weights and KV cache displace the target's KV blocks"
            )
        return (
            f"turns net-negative at B={self.batch_size}: verification is compute-bound "
            "and grows in k faster than acceptance repays it"
        )


def find_crossover(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile,
    *,
    batch_sizes: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512),
    avg_kv_len: int = 2048,
    k_max: int = 8,
) -> CrossoverResult:
    """Locate the crossover and label the regime that produced it."""
    curve = optimal_k_curve(
        model, device, cfg, profile,
        batch_sizes=batch_sizes, avg_kv_len=avg_kv_len, k_max=k_max,
    )

    off_at = next((p.batch_size for p in curve if p.best_k == 0), None)
    collapse_at = next((p.batch_size for p in curve if p.best_k <= 1), None)

    if off_at is None:
        regime = Regime.NO_CROSSOVER_IN_RANGE
    elif cfg.proposer == "draft":
        regime = Regime.DRAFT_MEMORY_PRESSURE
    else:
        regime = Regime.COMPUTE_BOUND

    return CrossoverResult(
        regime=regime,
        batch_size=off_at,
        k_collapses_at=collapse_at,
        curve=curve,
    )
