"""Cheap analytic ranking, to decide which configs are worth simulating.

The memory and SLO prunes are correctly *loose* -- the SLO prune uses a genuine lower
bound, so it must not reject anything that could work, which on a small model with plenty
of HBM means it rejects almost nothing. That leaves too many survivors to hand each one a
discrete-event simulation while staying inside the ten-second budget.

So there is a middle stage: score every survivor with closed-form arithmetic, then spend
the simulator only on the best few. The score has to be *ordinally* faithful rather than
accurate -- it decides who gets simulated, and the simulator decides who wins.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.cost.analytic import target_step_model
from specsim.cost.collectives import forward_pass_collective_time
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.spec_decode.step_model import optimal_k
from specsim.types import DeployConfig, DeviceSpec, ModelSpec


def steady_state_concurrency(
    *, qps: float, avg_output_tokens: float, tpot_s: float, max_num_seqs: int
) -> int:
    """Concurrency implied by Little's law, capped at the seat count.

    A request occupies a seat for roughly ``avg_output_tokens * tpot`` seconds, so offered
    concurrency is ``qps`` times that. Capped at ``max_num_seqs`` because beyond it
    requests queue rather than run -- which is exactly the regime where TTFT degrades and
    the simulator, not this estimate, has to be the judge.
    """
    offered = qps * avg_output_tokens * tpot_s
    return max(1, min(round(offered), max_num_seqs))


def resolve_k(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile | None,
    *,
    concurrency: int,
    avg_kv_len: int,
) -> DeployConfig:
    """Replace a config's placeholder ``k`` with the best one at this concurrency.

    Returns the config with ``proposer='off'`` when no draft length beats plain decoding,
    so "speculation does not help here" is representable rather than being forced to pick
    a losing k.
    """
    if cfg.proposer == "off" or profile is None:
        return cfg
    best_k, _ = optimal_k(
        model, device, cfg, profile,
        batch_size=concurrency, avg_kv_len=avg_kv_len,
        k_max=min(8, profile.max_k),
    )
    if best_k == 0:
        return DeployConfig(
            tp_size=cfg.tp_size,
            max_num_seqs=cfg.max_num_seqs,
            max_num_batched_tokens=cfg.max_num_batched_tokens,
            dtype=cfg.dtype,
            kv_dtype=cfg.kv_dtype,
            gpu_memory_utilization=cfg.gpu_memory_utilization,
            enable_prefix_caching=cfg.enable_prefix_caching,
            proposer="off",
            num_speculative_tokens=0,
        )
    return DeployConfig(
        tp_size=cfg.tp_size,
        max_num_seqs=cfg.max_num_seqs,
        max_num_batched_tokens=cfg.max_num_batched_tokens,
        dtype=cfg.dtype,
        kv_dtype=cfg.kv_dtype,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=cfg.enable_prefix_caching,
        proposer=cfg.proposer,
        num_speculative_tokens=best_k,
        draft_model=cfg.draft_model,
    )


@dataclass(frozen=True)
class AnalyticScore:
    cfg: DeployConfig
    concurrency: int
    tpot_ms: float
    tokens_per_s: float
    """Output tokens per second at this concurrency -- the driver of $/M tokens."""

    @property
    def rank_key(self) -> tuple[float, float]:
        """Sort key: throughput first, then latency. Higher throughput ranks earlier."""
        return (-self.tokens_per_s, self.tpot_ms)


def score(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    profile: AcceptanceProfile | None,
    *,
    concurrency: int,
    avg_kv_len: int,
) -> AnalyticScore:
    """Closed-form TPOT and throughput at a fixed concurrency."""
    target = target_step_model(model, device, cfg)
    tokens_this_step = concurrency * cfg.tokens_per_seq_per_step
    step = target.forward_time(tokens_this_step, concurrency * avg_kv_len)
    step = step + forward_pass_collective_time(
        model, device, cfg.tp_size, tokens_this_step, cfg.dtype
    )

    emitted_per_seq = 1.0
    if cfg.spec_decode_enabled and profile is not None:
        emitted_per_seq = profile.expected_tokens(cfg.num_speculative_tokens).mean

    tpot_s = step.mean / emitted_per_seq
    return AnalyticScore(
        cfg=cfg,
        concurrency=concurrency,
        tpot_ms=tpot_s * 1000.0,
        tokens_per_s=concurrency * emitted_per_seq / max(step.mean, 1e-12),
    )


def shortlist(
    model: ModelSpec,
    device: DeviceSpec,
    candidates: list[DeployConfig],
    profile: AcceptanceProfile | None,
    *,
    qps: float,
    avg_output_tokens: float,
    avg_kv_len: int,
    limit: int,
) -> list[DeployConfig]:
    """Resolve ``k``, score analytically, and return the best ``limit`` for simulation.

    De-duplicates, because collapsing ``k`` maps several enumerated configs onto the same
    resolved one -- and once ``k`` resolves to 0 the speculative and non-speculative
    branches of the space become literally identical.
    """
    resolved: dict[tuple[object, ...], AnalyticScore] = {}
    for cfg in candidates:
        # First pass at concurrency uses a nominal TPOT to seed Little's law; the estimate
        # is only used to pick which configs get simulated, so one iteration suffices.
        concurrency = steady_state_concurrency(
            qps=qps, avg_output_tokens=avg_output_tokens,
            tpot_s=0.020, max_num_seqs=cfg.max_num_seqs,
        )
        final = resolve_k(
            model, device, cfg, profile,
            concurrency=concurrency, avg_kv_len=avg_kv_len,
        )
        key = (
            final.tp_size, final.max_num_seqs, final.max_num_batched_tokens,
            final.dtype, final.kv_dtype, final.proposer, final.num_speculative_tokens,
        )
        if key in resolved:
            continue
        resolved[key] = score(
            model, device, final, profile,
            concurrency=concurrency, avg_kv_len=avg_kv_len,
        )

    ordered = sorted(resolved.values(), key=lambda s: s.rank_key)
    return [s.cfg for s in ordered[:limit]]
