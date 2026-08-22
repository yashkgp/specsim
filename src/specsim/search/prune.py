"""Cheap eliminations, run before anything expensive.

Two stages, in increasing cost:

1. **Memory prune** -- closed-form, microseconds. Rejects configs that cannot hold their
   own weights, or whose KV cache cannot fit the concurrency they promise.
2. **Analytic SLO prune** -- a *lower bound* on TPOT. If even the optimistic bound
   violates the SLO, no amount of simulation will rescue the config.

The second stage must use a genuine lower bound, not an estimate. Pruning on an estimate
would discard configs that actually satisfy the SLO, and a search that silently drops the
right answer is worse than a slow one.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.cost.analytic import target_step_model
from specsim.cost.memory import InfeasibleConfigError, compute_budget
from specsim.types import SLO, DeployConfig, DeviceSpec, ModelSpec


@dataclass(frozen=True)
class PruneStats:
    total: int = 0
    memory_rejected: int = 0
    slo_rejected: int = 0
    survivors: int = 0

    def summary(self) -> str:
        pct = 100.0 * self.survivors / max(self.total, 1)
        return (
            f"{self.total} candidates -> {self.memory_rejected} rejected on memory, "
            f"{self.slo_rejected} on an analytic SLO bound, {self.survivors} survive "
            f"({pct:.1f}%)"
        )


def min_kv_tokens_needed(cfg: DeployConfig, avg_seq_len: int) -> int:
    """KV tokens required to actually run ``max_num_seqs`` concurrent sequences."""
    return cfg.max_num_seqs * avg_seq_len


def passes_memory(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    *,
    avg_seq_len: int,
    draft_model: ModelSpec | None = None,
) -> bool:
    """Whether the config fits, and can hold the concurrency it advertises."""
    try:
        budget = compute_budget(model, device, cfg, draft_model=draft_model)
    except InfeasibleConfigError:
        return False
    if not budget.fits():
        return False
    # Use the pessimistic end of the KV-block interval: a config that only fits if the
    # unfitted activation constant happens to be favourable is not one to recommend.
    return budget.max_kv_tokens.lo >= min_kv_tokens_needed(cfg, avg_seq_len)


def tpot_lower_bound_ms(
    model: ModelSpec, device: DeviceSpec, cfg: DeployConfig, *, avg_kv_len: int
) -> float:
    """Optimistic TPOT bound: one sequence, best case, no queueing, no contention.

    A genuine lower bound. It assumes the most favourable batch (a single sequence, so no
    token-linear cost from others) and the optimistic end of the step-time interval, and
    for a speculative config it credits the maximum plausible acceptance. Anything it
    rejects cannot meet the SLO under any batch composition.
    """
    target = target_step_model(model, device, cfg)
    step = target.forward_time(cfg.tokens_per_seq_per_step, avg_kv_len)
    best_case = step.lo
    if cfg.spec_decode_enabled:
        # Credit every draft token as accepted -- the theoretical ceiling on speculation.
        best_case /= cfg.num_speculative_tokens + 1
    return best_case * 1000.0


def prune(
    model: ModelSpec,
    device: DeviceSpec,
    candidates: list[DeployConfig],
    slo: SLO,
    *,
    avg_seq_len: int,
    avg_kv_len: int,
    draft_model: ModelSpec | None = None,
) -> tuple[list[DeployConfig], PruneStats]:
    """Run both prune stages, returning survivors and what happened."""
    survivors: list[DeployConfig] = []
    mem_rejected = 0
    slo_rejected = 0

    for cfg in candidates:
        if not passes_memory(
            model, device, cfg, avg_seq_len=avg_seq_len, draft_model=draft_model
        ):
            mem_rejected += 1
            continue
        if slo.tpot_ms_p90 is not None:
            bound = tpot_lower_bound_ms(model, device, cfg, avg_kv_len=avg_kv_len)
            if bound > slo.tpot_ms_p90:
                slo_rejected += 1
                continue
        survivors.append(cfg)

    return survivors, PruneStats(
        total=len(candidates),
        memory_rejected=mem_rejected,
        slo_rejected=slo_rejected,
        survivors=len(survivors),
    )
