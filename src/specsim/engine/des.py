"""Virtual-time engine loop: drive the scheduler, cost each step, record percentiles.

Not an event queue in the classic sense. vLLM's engine is a synchronous step loop -- it
composes a batch, runs it, advances, repeats -- so the faithful simulation is the same
loop in virtual time, with arrivals injected when the clock passes them. Introducing an
event heap would model a concurrency the real engine does not have.

Everything recorded is per-request, and results are reported as percentiles. Means hide
exactly the behaviour that matters here: a preemption cliff or a queue that builds under
load shows up in p90 and is invisible in the average.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from specsim.cost.analytic import (
    per_step_overhead,
    target_step_model,
)
from specsim.cost.collectives import forward_pass_collective_time
from specsim.sched.batch import RequestState
from specsim.sched.vllm_v1 import VllmV1Scheduler
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.types import DeployConfig, DeviceSpec, Estimate, ModelSpec

MAX_STEPS = 2_000_000
"""Hard stop. A scheduler bug that stops making progress should fail loudly, not hang."""


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated percentile. ``q`` in [0, 100]."""
    if not values:
        raise ValueError("cannot take a percentile of no values")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = (len(ordered) - 1) * q / 100.0
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


@dataclass
class SimResult:
    """Outcome of one simulated run."""

    requests: list[RequestState]
    sim_seconds: float
    steps: int
    preemptions: int
    verify_steps: int
    cached_prefill_tokens: int
    unfinished: int
    step_time_rel_width: float = 0.0
    """Mean relative CI width of the step-time estimates, carried through to outputs."""
    _ttft: list[float] = field(default_factory=list, repr=False)
    _tpot: list[float] = field(default_factory=list, repr=False)
    _e2e: list[float] = field(default_factory=list, repr=False)

    def __post_init__(self) -> None:
        self._ttft = [r.ttft_ms for r in self.requests if r.ttft_ms is not None]
        self._tpot = [r.tpot_ms for r in self.requests if r.tpot_ms is not None]
        self._e2e = [r.e2e_ms for r in self.requests if r.e2e_ms is not None]

    def ttft_ms(self, q: float = 90.0) -> float | None:
        return percentile(self._ttft, q) if self._ttft else None

    def tpot_ms(self, q: float = 90.0) -> float | None:
        return percentile(self._tpot, q) if self._tpot else None

    def e2e_ms(self, q: float = 90.0) -> float | None:
        return percentile(self._e2e, q) if self._e2e else None

    @property
    def output_tokens(self) -> float:
        return sum(r.generated_tokens for r in self.requests)

    @property
    def output_throughput(self) -> float:
        """Generated tokens per second of wall clock."""
        return self.output_tokens / max(self.sim_seconds, 1e-9)

    def slo_goodput(
        self,
        *,
        ttft_ms_p90: float | None,
        tpot_ms_p90: float | None,
        e2e_ms_p90: float | None,
    ) -> float:
        """Fraction of finished requests meeting every specified target.

        Per-request rather than aggregate-percentile, because "94% of requests met the
        SLO" is the number a capacity plan actually needs, and it is not recoverable from
        a p90 alone.
        """
        finished = [r for r in self.requests if r.finish_s is not None]
        if not finished:
            return 0.0
        ok = 0
        for r in finished:
            if ttft_ms_p90 is not None and (r.ttft_ms is None or r.ttft_ms > ttft_ms_p90):
                continue
            if tpot_ms_p90 is not None and r.tpot_ms is not None and r.tpot_ms > tpot_ms_p90:
                continue
            if e2e_ms_p90 is not None and (r.e2e_ms is None or r.e2e_ms > e2e_ms_p90):
                continue
            ok += 1
        return ok / len(finished)


def simulate(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    scheduler: VllmV1Scheduler,
    arrivals: list[RequestState],
    profile: AcceptanceProfile | None = None,
) -> SimResult:
    """Run the engine loop until every request finishes.

    ``arrivals`` must be sorted by arrival time. ``profile`` is required whenever ``cfg``
    enables speculation, since expected tokens per round comes from it.
    """
    if cfg.spec_decode_enabled and profile is None:
        raise ValueError("a speculative config needs an AcceptanceProfile")

    target = target_step_model(model, device, cfg)
    overhead = per_step_overhead()

    expected_tokens = 1.0
    if cfg.spec_decode_enabled:
        assert profile is not None
        expected_tokens = profile.expected_tokens(cfg.num_speculative_tokens).mean

    pending = sorted(arrivals, key=lambda r: r.arrival_s)
    next_arrival = 0
    now = 0.0
    steps = 0
    rel_widths: list[float] = []

    while True:
        while next_arrival < len(pending) and pending[next_arrival].arrival_s <= now:
            scheduler.add_request(pending[next_arrival])
            next_arrival += 1

        if not scheduler.has_work:
            if next_arrival >= len(pending):
                break
            # Idle: jump the clock to the next arrival rather than stepping through
            # empty batches, which is both faster and what the real engine does.
            now = pending[next_arrival].arrival_s
            continue

        batch = scheduler.step()
        if batch.is_empty:
            if next_arrival < len(pending):
                now = max(now, pending[next_arrival].arrival_s)
                continue
            break

        step_time = _step_time(model, device, cfg, target, overhead, batch)
        rel_widths.append(step_time.rel_width)
        now += step_time.mean

        emitted = expected_tokens if batch.is_spec_verify else 1.0
        scheduler.commit(batch, now_s=now, tokens_emitted=emitted)

        steps += 1
        if steps > MAX_STEPS:
            raise RuntimeError(
                f"exceeded {MAX_STEPS} steps with "
                f"{len(scheduler.running) + len(scheduler.waiting)} requests outstanding "
                "-- the scheduler is not making progress"
            )

    everyone = scheduler.finished + scheduler.running + scheduler.waiting
    return SimResult(
        requests=everyone,
        sim_seconds=now,
        steps=steps,
        preemptions=scheduler.stats.preemptions,
        verify_steps=scheduler.stats.verify_steps,
        cached_prefill_tokens=scheduler.stats.cached_prefill_tokens,
        unfinished=len(scheduler.running) + len(scheduler.waiting),
        step_time_rel_width=(sum(rel_widths) / len(rel_widths)) if rel_widths else 0.0,
    )


def _step_time(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    target: object,
    overhead: Estimate,
    batch: object,
) -> Estimate:
    """Cost one scheduled step.

    Draft cost is deliberately *not* added here. In the DES the step model's job is the
    target forward pass; the speculative round's draft and rejection terms are handled by
    :mod:`specsim.spec_decode.step_model`, which is what the recommendation path uses.
    Adding them in both places would double-count, and this loop exists for queueing and
    percentile behaviour rather than for the speculative arithmetic.
    """
    from specsim.cost.analytic import LinearStepModel  # local import for typing clarity
    from specsim.sched.batch import BatchDescriptor

    assert isinstance(target, LinearStepModel)
    assert isinstance(batch, BatchDescriptor)
    collectives = forward_pass_collective_time(
        model, device, cfg.tp_size, batch.num_tokens, cfg.dtype
    )
    return target.forward_time(batch.num_tokens, batch.sum_kv_len) + collectives + overhead
