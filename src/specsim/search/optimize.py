"""Evaluate survivors and return a Pareto frontier.

Objective: minimise ``$/M output tokens`` subject to the SLO at the target QPS. The result
is a frontier over ``(cost, TPOT p90)`` rather than a single winner, because the tradeoff
between them is a business decision specsim has no standing to make -- a config that is
30% cheaper and 20% slower is the right answer for some deployments and wrong for others.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.cost.memory import compute_budget
from specsim.engine.des import SimResult, simulate
from specsim.sched.batch import RequestState
from specsim.sched.vllm_v1 import VllmV1Scheduler
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.types import SLO, DeployConfig, DeviceSpec, Estimate, ModelSpec


@dataclass(frozen=True)
class Evaluation:
    """One config, simulated on a single replica and scaled to the whole node."""

    cfg: DeployConfig
    result: SimResult
    gpus: int
    hourly_cost_usd: float
    slo: SLO

    @property
    def replicas(self) -> int:
        """Independent engine replicas the GPU budget affords at this ``tp_size``.

        A config with ``tp=1`` on four GPUs is four replicas, not one -- and it therefore
        serves roughly four times the traffic for the same money. Charging all four GPUs
        while simulating one replica would make low-TP configs look four times more
        expensive than they are, and would systematically over-recommend tensor
        parallelism. The simulation runs one replica against its share of the offered
        load; throughput scales back up here.
        """
        return max(1, self.gpus // self.cfg.tp_size)

    @property
    def total_throughput(self) -> float:
        """Output tokens per second across every replica."""
        return self.result.output_throughput * self.replicas

    @property
    def cost_per_million_tokens(self) -> float:
        """Dollars per million generated tokens across the whole GPU budget."""
        tokens_per_hour = self.total_throughput * 3600.0
        if tokens_per_hour <= 0:
            return float("inf")
        return self.hourly_cost_usd * self.gpus * 1e6 / tokens_per_hour

    @property
    def tpot_p90_ms(self) -> float:
        value = self.result.tpot_ms(90.0)
        return float("inf") if value is None else value

    @property
    def ttft_p90_ms(self) -> float:
        value = self.result.ttft_ms(90.0)
        return float("inf") if value is None else value

    @property
    def goodput(self) -> float:
        return self.result.slo_goodput(
            ttft_ms_p90=self.slo.ttft_ms_p90,
            tpot_ms_p90=self.slo.tpot_ms_p90,
            e2e_ms_p90=self.slo.e2e_ms_p90,
        )

    @property
    def violations(self) -> list[str]:
        """Every reason this config fails, in the user's terms.

        Returned as a list rather than a bool so a refusal can name the *binding*
        constraint. Reporting only TPOT when the real problem is a queue that never
        drained produces a refusal the user cannot act on -- they look at a TPOT well
        inside target and conclude the tool is broken.
        """
        reasons: list[str] = []
        if self.result.unfinished > 0:
            reasons.append(
                f"the queue never drained -- {self.result.unfinished} of "
                f"{len(self.result.requests)} requests were still outstanding when the "
                "workload ended, so this config cannot sustain the offered load at all"
            )
        if self.slo.ttft_ms_p90 is not None and self.ttft_p90_ms > self.slo.ttft_ms_p90:
            reasons.append(
                f"TTFT p90 {self.ttft_p90_ms:.0f} ms exceeds the "
                f"{self.slo.ttft_ms_p90:.0f} ms target"
            )
        if self.slo.tpot_ms_p90 is not None and self.tpot_p90_ms > self.slo.tpot_ms_p90:
            reasons.append(
                f"TPOT p90 {self.tpot_p90_ms:.1f} ms exceeds the "
                f"{self.slo.tpot_ms_p90:.1f} ms target"
            )
        if self.result.preemptions > 0 and reasons:
            reasons.append(
                f"({self.result.preemptions} preemptions -- KV cache exhausted, which is "
                "usually the underlying cause)"
            )
        return reasons

    @property
    def meets_slo(self) -> bool:
        return not self.violations

    def tpot_estimate(self) -> Estimate:
        """TPOT p90 as an interval, widened by the step model's own uncertainty.

        The DES advances on mean step times, so its percentiles are point values. Rather
        than print them bare -- which the no-bare-floats rule forbids -- the mean relative
        CI width of the underlying step estimates is carried onto the percentile.
        """
        from specsim.types import Fidelity, Provenance

        rel = self.result.step_time_rel_width / 2.0
        return Estimate.from_rel(
            self.tpot_p90_ms,
            rel,
            Fidelity.INTERPOLATED,
            Provenance.THIRD_PARTY,
            sources=("specdecode-bench",),
        )


def evaluate(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    *,
    gpus: int,
    slo: SLO,
    arrivals: list[RequestState],
    profile: AcceptanceProfile | None,
    prefix_cache_hit_rate: float,
    draft_model: ModelSpec | None = None,
) -> Evaluation:
    """Simulate one replica of ``cfg`` against its share of the offered load.

    With ``gpus // tp_size`` replicas behind a load balancer, each sees roughly
    ``1/replicas`` of the traffic. Rather than re-generate arrivals per config -- which
    would compare configs against different random workloads -- the same arrival sequence
    is thinned by taking every ``replicas``-th request, preserving both the shape
    distribution and reproducibility.
    """
    budget = compute_budget(model, device, cfg, draft_model=draft_model)
    scheduler = VllmV1Scheduler(
        cfg,
        total_kv_blocks=int(budget.num_kv_blocks.mean),
        prefix_cache_hit_rate=prefix_cache_hit_rate,
    )
    replicas = max(1, gpus // cfg.tp_size)
    fresh = [
        RequestState(
            request_id=r.request_id,
            arrival_s=r.arrival_s,
            prompt_tokens=r.prompt_tokens,
            output_tokens=r.output_tokens,
        )
        for r in arrivals[::replicas]
    ]
    result = simulate(model, device, cfg, scheduler, fresh, profile)
    return Evaluation(
        cfg=cfg,
        result=result,
        gpus=gpus,
        hourly_cost_usd=device.hourly_cost_usd,
        slo=slo,
    )


def _config_complexity(evaluation: Evaluation) -> tuple[int, int, int]:
    """Tie-break key: prefer the least elaborate config that performs identically.

    When several configs land on the same cost and latency -- which happens constantly,
    because at low concurrency the token budget is never the binding constraint -- there is
    no reason to recommend the one with the largest numbers. Presenting five
    indistinguishable variants as "alternatives" would also be actively misleading about
    how much choice the user has.
    """
    cfg = evaluation.cfg
    return (cfg.tp_size, cfg.max_num_batched_tokens, cfg.max_num_seqs)


def pareto_frontier(
    evaluations: list[Evaluation],
    *,
    cost_tol: float = 0.01,
    tpot_tol: float = 0.01,
) -> list[Evaluation]:
    """Configs not dominated on both cost and TPOT p90 simultaneously.

    Ties within ``cost_tol`` / ``tpot_tol`` (relative) collapse to the simplest member, so
    the frontier reports genuinely different tradeoffs rather than numerical duplicates.
    """
    frontier: list[Evaluation] = []
    for candidate in evaluations:
        dominated = any(
            other is not candidate
            and other.cost_per_million_tokens <= candidate.cost_per_million_tokens
            and other.tpot_p90_ms <= candidate.tpot_p90_ms
            and (
                other.cost_per_million_tokens < candidate.cost_per_million_tokens
                or other.tpot_p90_ms < candidate.tpot_p90_ms
            )
            for other in evaluations
        )
        if not dominated:
            frontier.append(candidate)

    deduped: list[Evaluation] = []
    for candidate in sorted(frontier, key=_config_complexity):
        twin = next(
            (
                kept
                for kept in deduped
                if abs(kept.cost_per_million_tokens - candidate.cost_per_million_tokens)
                <= cost_tol * max(kept.cost_per_million_tokens, 1e-9)
                and abs(kept.tpot_p90_ms - candidate.tpot_p90_ms)
                <= tpot_tol * max(kept.tpot_p90_ms, 1e-9)
            ),
            None,
        )
        if twin is None:
            deduped.append(candidate)
    return sorted(deduped, key=lambda e: e.cost_per_million_tokens)
