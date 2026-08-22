"""Config space enumeration."""

from __future__ import annotations

from collections.abc import Iterator

from specsim.types import DeployConfig, DeviceSpec

MAX_NUM_SEQS_CHOICES = (16, 32, 64, 128, 256, 512)
MAX_BATCHED_TOKENS_CHOICES = (512, 1024, 2048, 4096, 8192, 16384)
K_CHOICES = tuple(range(1, 9))


def divisors_up_to(n: int, limit: int) -> tuple[int, ...]:
    """Powers-of-two-friendly divisors of ``n`` no greater than ``limit``.

    Tensor parallelism must divide the GPU count, and vLLM additionally requires it to
    divide the attention head count, which in practice makes non-power-of-two TP degrees
    rarely viable. Enumerating them anyway would inflate the space with configs the memory
    prune then rejects.
    """
    return tuple(d for d in (1, 2, 4, 8) if n % d == 0 and d <= limit)


def enumerate_configs(
    device: DeviceSpec,
    *,
    gpus: int,
    proposers: tuple[str, ...] = ("off", "eagle3"),
    dtypes: tuple[str, ...] = ("bf16",),
    kv_dtypes: tuple[str, ...] = ("bf16", "fp8"),
    gpu_memory_utilization: float = 0.90,
    enable_prefix_caching: bool = True,
    draft_model: str | None = None,
    placeholder_k: int = 1,
) -> Iterator[DeployConfig]:
    """Every candidate config, before pruning.

    TP is capped at the NVLink domain size: V1 does not model tensor parallelism spanning
    domains, and offering a config from a regime we have no data for would be worse than
    not offering it.

    **``k`` is deliberately not an axis here.** The best draft length follows from the
    step model at a given concurrency -- it is a closed-form choice, not something to
    discover by simulating eight variants. Sweeping it would multiply the space eightfold
    to rediscover an answer arithmetic already gives, and it would be the wrong shape of
    answer anyway: the recommendation is a *schedule* of k over concurrency, not one k.
    Configs are emitted with ``placeholder_k`` and the real value is resolved by
    :func:`specsim.search.rank.resolve_k`.
    """
    tp_sizes = divisors_up_to(gpus, device.max_tp_size(gpus))
    for tp in tp_sizes:
        for seqs in MAX_NUM_SEQS_CHOICES:
            for tokens in MAX_BATCHED_TOKENS_CHOICES:
                if tokens < seqs:
                    # A token budget below the seat count cannot even give every admitted
                    # sequence one decode token per step.
                    continue
                for dtype in dtypes:
                    for kv_dtype in kv_dtypes:
                        if kv_dtype == "fp8" and "fp8" not in device.peak_flops:
                            continue
                        for proposer in proposers:
                            yield DeployConfig(
                                tp_size=tp,
                                max_num_seqs=seqs,
                                max_num_batched_tokens=tokens,
                                dtype=dtype,
                                kv_dtype=kv_dtype,
                                gpu_memory_utilization=gpu_memory_utilization,
                                enable_prefix_caching=enable_prefix_caching,
                                proposer=proposer,
                                num_speculative_tokens=(
                                    0 if proposer == "off" else placeholder_k
                                ),
                                draft_model=draft_model if proposer == "draft" else None,
                            )
