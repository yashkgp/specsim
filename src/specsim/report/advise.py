"""The recommendation: search, rank, and render something you can run.

Refusal is a first-class outcome here. specsim has a literature-calibrated operator model
for exactly one device (H100 SXM), and asking it about anything else without
``--allow-analytic`` produces a refusal rather than a guess -- the spec's third principle,
enforced.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from specsim.cost.analytic import CALIBRATED_DEVICE
from specsim.report.emit import (
    DATA_PARALLEL_WARNING,
    dynamic_sd_table,
    serve_command,
    serve_flags,
    table_is_worth_emitting,
)
from specsim.search.optimize import Evaluation, evaluate, pareto_frontier
from specsim.search.prune import PruneStats, prune
from specsim.search.rank import shortlist
from specsim.search.space import enumerate_configs
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.spec_decode.step_model import (
    CurvePoint,
    find_crossover,
    optimal_k_curve,
)
from specsim.types import SLO, DeviceSpec, ModelSpec
from specsim.workload.arrivals import from_shapes


class RefusedError(RuntimeError):
    """Raised when specsim has no calibrated basis for an answer.

    Carries the remediation in its message, because a refusal the user cannot act on is
    just an error.
    """


@dataclass
class Advice:
    """A complete recommendation."""

    model: ModelSpec
    device: DeviceSpec
    gpus: int
    qps: float
    slo: SLO
    top: Evaluation
    alternatives: list[Evaluation]
    curve: list[CurvePoint]
    table: list[tuple[int, int, int]]
    profile: AcceptanceProfile | None
    prune_stats: PruneStats
    elapsed_s: float
    low_confidence: bool
    warnings: list[str]

    def render(self) -> str:
        lines: list[str] = []
        stamp = "LOW CONFIDENCE" if self.low_confidence else (
            f"{self.top.tpot_estimate().fidelity.name} · "
            f"{self.top.tpot_estimate().provenance.name}"
        )
        cfg = self.top.cfg
        tpot = self.top.tpot_estimate()

        lines.append(
            f"Top config (TPOT p90 = {tpot.format('ms', 1)}, "
            f"${self.top.cost_per_million_tokens:.2f}/M tok, "
            f"{self.top.goodput * 100:.0f}% SLO goodput)   [{stamp}]"
        )
        lines.append(
            f"  tp={cfg.tp_size}  max_num_seqs={cfg.max_num_seqs}  "
            f"max_num_batched_tokens={cfg.max_num_batched_tokens}  kv={cfg.kv_dtype}"
        )

        if self.profile is not None and cfg.spec_decode_enabled:
            alpha = " ".join(f"{a:.2f}" for a in self.profile.alpha[: cfg.num_speculative_tokens])
            et = self.profile.expected_tokens(cfg.num_speculative_tokens)
            geo_err = self.profile.geometric_overshoot(cfg.num_speculative_tokens)
            lines.append(
                f"  speculative: {cfg.proposer}, k={cfg.num_speculative_tokens}   "
                f"(alpha = [{alpha}], domain={self.profile.domain}, "
                f"src: {','.join(self.profile.sources)})"
            )
            lines.append(
                f"  → E[tokens] = {et.format(precision=2)} per round; "
                f"the constant-alpha assumption would be {geo_err * 100:+.1f}% off"
            )

        if self.table and table_is_worth_emitting(self.table):
            lines.append("")
            lines.append("  Draft length collapses under load — paste the table, don't pick one k:")
            entries = ",".join(f"[{a},{b},{k}]" for a, b, k in self.table)
            lines.append(f'    "num_speculative_tokens_per_batch_size": [{entries}]')

        if self.warnings:
            lines.append("")
            for warning in self.warnings:
                lines.append(f"  ⚠ {warning}")

        lines.append("")
        lines.append("Suggested vLLM flags (verify model compatibility before serving):")
        for line in serve_command(self.model.hf_id, cfg, self.table).splitlines():
            lines.append(f"  {line}")

        if self.alternatives:
            lines.append("")
            lines.append("Alternatives (Pareto frontier):")
            for i, alt in enumerate(self.alternatives, start=2):
                acfg = alt.cfg
                spec = (
                    f"{acfg.proposer} k={acfg.num_speculative_tokens}"
                    if acfg.spec_decode_enabled
                    else "no spec"
                )
                lines.append(
                    f"  {i}. tp={acfg.tp_size} seqs={acfg.max_num_seqs} "
                    f"tokens={acfg.max_num_batched_tokens} kv={acfg.kv_dtype} {spec}  "
                    f"${alt.cost_per_million_tokens:.2f}/M tok, "
                    f"TPOT p90 = {alt.tpot_p90_ms:.1f} ms"
                )

        lines.append("")
        lines.append(
            f"({self.prune_stats.summary()}; searched in {self.elapsed_s:.2f}s)"
        )
        return "\n".join(lines)


def check_calibration(device: DeviceSpec, allow_analytic: bool) -> None:
    """Apply the same refusal to recommendations and standalone curves."""
    if device.name != CALIBRATED_DEVICE and not allow_analytic:
        raise RefusedError(
            f"REFUSED: no calibrated operator model for {device.name!r}. specsim will not "
            f"extrapolate kernel times across hardware -- only {CALIBRATED_DEVICE!r} has "
            "efficiency factors calibrated against published measurement. Re-run with "
            "--allow-analytic to get a datasheet roofline bound stamped LOW "
            "CONFIDENCE."
        )


def advise(
    model: ModelSpec,
    device: DeviceSpec,
    *,
    gpus: int,
    qps: float,
    slo: SLO,
    profile: AcceptanceProfile | None,
    request_shapes: list[tuple[int, int]],
    duration_s: float = 60.0,
    prefix_cache_hit_rate: float = 0.0,
    allow_analytic: bool = False,
    proposers: tuple[str, ...] = ("off", "eagle3"),
    top_k: int = 5,
    simulate_top: int = 24,
    data_parallel: bool = False,
) -> Advice:
    """Search the config space and return the best configs, with a runnable command."""
    started = time.perf_counter()

    check_calibration(device, allow_analytic)

    if any(p != "off" for p in proposers) and profile is None:
        raise RefusedError(
            "REFUSED: speculative proposers were requested but no acceptance profile was "
            "supplied. Acceptance is measured, never guessed -- pass --trace to use a "
            "measured profile, or --proposers off to search without speculation."
        )

    avg_prompt = sum(p for p, _ in request_shapes) / len(request_shapes)
    avg_output = sum(o for _, o in request_shapes) / len(request_shapes)
    avg_seq_len = int(avg_prompt + avg_output)
    avg_kv_len = int(avg_prompt + avg_output / 2)

    candidates = list(enumerate_configs(device, gpus=gpus, proposers=proposers))
    survivors, stats = prune(
        model, device, candidates, slo, avg_seq_len=avg_seq_len, avg_kv_len=avg_kv_len
    )
    if not survivors:
        raise RefusedError(
            f"REFUSED: no config survives pruning. {stats.summary()}. The model may not "
            f"fit on {gpus}x{device.name} at this concurrency, or the SLO may be "
            "unreachable on this hardware."
        )

    # The prune is a correctness filter, not a budget filter -- it uses a genuine lower
    # bound so it must not drop anything that could work, which on a model with HBM to
    # spare means it drops almost nothing. The analytic shortlist is what keeps the search
    # inside its time budget: score everything in closed form, simulate only the best few.
    finalists = shortlist(
        model, device, survivors, profile,
        qps=qps, avg_output_tokens=avg_output, avg_kv_len=avg_kv_len,
        limit=simulate_top,
    )

    arrivals = from_shapes(request_shapes, qps=qps)
    evaluations = [
        evaluate(
            model, device, cfg,
            gpus=gpus, slo=slo, arrivals=arrivals, profile=profile,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
        )
        for cfg in finalists
    ]
    feasible = [e for e in evaluations if e.meets_slo]
    if not feasible:
        # Rank by how few things are wrong, then by latency, so the reported near-miss is
        # genuinely the closest rather than merely the fastest among failures.
        closest = min(evaluations, key=lambda e: (len(e.violations), e.tpot_p90_ms))
        detail = "; ".join(closest.violations)
        raise RefusedError(
            f"REFUSED: no config meets the SLO at {qps} QPS. The closest "
            f"(tp={closest.cfg.tp_size} max_num_seqs={closest.cfg.max_num_seqs} "
            f"max_num_batched_tokens={closest.cfg.max_num_batched_tokens}) fails because "
            f"{detail}. Reduce QPS, relax the SLO, or add GPUs."
        )

    frontier = pareto_frontier(feasible)
    top = min(frontier, key=lambda e: e.cost_per_million_tokens)

    curve: list[CurvePoint] = []
    table: list[tuple[int, int, int]] = []
    warnings: list[str] = []

    if top.cfg.spec_decode_enabled and profile is not None:
        curve = optimal_k_curve(
            model, device, top.cfg, profile,
            avg_kv_len=avg_kv_len,
            k_max=min(8, profile.max_k),
        )
        table = dynamic_sd_table(curve, max_batch_size=top.cfg.max_num_seqs)
        if table_is_worth_emitting(table):
            warnings.append(DATA_PARALLEL_WARNING)
            if data_parallel:
                warnings.append(
                    "you passed --data-parallel-size > 1, so this table will be IGNORED "
                    "and vLLM will use the static k instead"
                )
        crossover = find_crossover(
            model, device, top.cfg, profile, avg_kv_len=avg_kv_len,
            k_max=min(8, profile.max_k),
        )
        warnings.append(f"crossover: {crossover.describe()}")
        if profile.proposer == "ngram":
            warnings.append(
                f"n-gram acceptance is a property of how repetitive the text is, not of a "
                f"trained model. This profile was measured on '{profile.domain}' and does "
                "not transfer to other workloads (measured alpha_1 spans 0.157-0.649 "
                "across domains)."
            )

    if model.is_moe:
        warnings.append(
            "MoE routing assumed uniform; real expert imbalance will degrade this estimate"
        )
    if device.name != CALIBRATED_DEVICE:
        warnings.append(
            f"{device.name} has no calibrated operator model -- every number here is a "
            "datasheet roofline bound, not a prediction"
        )

    return Advice(
        model=model,
        device=device,
        gpus=gpus,
        qps=qps,
        slo=slo,
        top=top,
        alternatives=[e for e in frontier if e is not top][: top_k - 1],
        curve=curve,
        table=table,
        profile=profile,
        prune_stats=stats,
        elapsed_s=time.perf_counter() - started,
        low_confidence=device.name != CALIBRATED_DEVICE,
        warnings=warnings,
    )


def advice_to_dict(advice: Advice) -> dict[str, object]:
    """Machine-readable form of the same content, for ``--json``."""
    tpot = advice.top.tpot_estimate()
    return {
        "model": advice.model.hf_id,
        "device": advice.device.name,
        "gpus": advice.gpus,
        "qps": advice.qps,
        "low_confidence": advice.low_confidence,
        "top": {
            "tp_size": advice.top.cfg.tp_size,
            "max_num_seqs": advice.top.cfg.max_num_seqs,
            "max_num_batched_tokens": advice.top.cfg.max_num_batched_tokens,
            "dtype": advice.top.cfg.dtype,
            "kv_cache_dtype": advice.top.cfg.kv_dtype,
            "proposer": advice.top.cfg.proposer,
            "num_speculative_tokens": advice.top.cfg.num_speculative_tokens,
            "tpot_p90_ms": {
                "mean": tpot.mean, "lo": tpot.lo, "hi": tpot.hi,
                "fidelity": tpot.fidelity.name, "provenance": tpot.provenance.name,
                "sources": list(tpot.sources),
            },
            "ttft_p90_ms": advice.top.ttft_p90_ms,
            "cost_per_million_tokens_usd": advice.top.cost_per_million_tokens,
            "slo_goodput": advice.top.goodput,
            "preemptions": advice.top.result.preemptions,
        },
        "num_speculative_tokens_per_batch_size": [list(t) for t in advice.table],
        "optimal_k_curve": [
            {"batch_size": p.batch_size, "best_k": p.best_k, "speedup": p.speedup.mean}
            for p in advice.curve
        ],
        "serve_flags": serve_flags(advice.model.hf_id, advice.top.cfg, advice.table),
        "warnings": advice.warnings,
    }
