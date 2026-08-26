"""The step-time sweep. One of the two modules D-007 deferred until hardware existed.

Three properties matter more here than in any other module in specsim, all for the same
reason: this code runs on a clock that costs money.

**Value-ordered.** Stages run most-valuable first, so a sweep cut short by its budget
loses the least useful measurement rather than an arbitrary one. The ordering is not
cosmetic -- the cheapest stage (:data:`HOLDOUT`, four minutes) is the one that converts a
"not claimed" row in VALIDATION.md, while the most expensive (:data:`REJECTION`) retires
a constant that only matters at large batch with large ``k``.

**Resumable.** Every point commits to the ProfileDB as it is taken, and a restarted sweep
skips what it already holds. A killed run loses seconds, not the session.

**Self-checking.** specsim predicts every point before measuring it, and the prediction is
stored next to the measurement. A systematically wrong number shows up in the first few
lines of output rather than after you have shut the instance down -- which is the whole
argument for writing this module *before* renting anything.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field

from specsim.cost.analytic import target_step_model
from specsim.profile.backend import Backend
from specsim.profile.db import ProfileDB, SampleKind, StepSample
from specsim.spec_decode.step_model import baseline_step_time
from specsim.types import DeployConfig, DeviceSpec, ModelSpec

# -- the grid --------------------------------------------------------------------------

FIT_BATCHES = (1, 2, 4, 8, 16, 32, 64, 128, 256)
FIT_CONTEXTS = (128, 512, 2048, 8192)
HOLDOUT_BATCHES = (3, 12, 48, 192)
HOLDOUT_CONTEXTS = (256, 1024, 4096)
PREFILL_CHUNKS = (512, 1024, 2048, 4096, 8192)
PREFILL_PREFIXES = (0, 2048, 8192)
KV_BLOCK_CONFIGS = (
    # (max_num_seqs, max_num_batched_tokens, gpu_memory_utilization)
    (32, 2048, 0.90), (64, 4096, 0.90), (128, 8192, 0.90),
    (256, 8192, 0.85), (256, 16384, 0.90), (512, 16384, 0.95),
)
REJECTION_BATCHES = (8, 32, 128, 256)
REJECTION_KS = (1, 2, 3, 5, 7)

GEN_TOKENS = 64
"""Decode steps per timing point. The difference method divides by ``GEN_TOKENS - 1``, so
this sets how much per-call overhead is amortised away."""


@dataclass(frozen=True)
class Stage:
    """One block of the sweep, with the value argument for its position written down."""

    name: str
    rationale: str


FIT = Stage("fit", "the three roofline coefficients, self-measured")
HOLDOUT = Stage("holdout", "out-of-sample MAPE -- converts a 'not claimed' row")
PREFILL = Stage("prefill", "completes the prefill half of the MAPE row")
KV_BLOCKS = Stage("kv_blocks", "retires the activation term's +/-30%")
REJECTION = Stage("rejection", "retires REJECTION_SAMPLER_COST_PER_TOKEN_S; cut first")

DEFAULT_ORDER: tuple[Stage, ...] = (FIT, HOLDOUT, PREFILL, KV_BLOCKS, REJECTION)


# -- budget ------------------------------------------------------------------------------


@dataclass
class BudgetGuard:
    """Stops the sweep before the instance's auto-terminate does.

    The auto-terminate is the hard cap; this is the soft one that lets the sweep finish
    tidily -- flushing, printing a summary, and leaving a DB that says what it holds.
    Being killed by the hard cap loses the summary, not the data.
    """

    budget_usd: float
    hourly_usd: float
    reserve_s: float = 120.0
    """Held back for teardown and the summary."""
    started: float = field(default_factory=time.perf_counter)

    @property
    def total_s(self) -> float:
        return (self.budget_usd / self.hourly_usd) * 3600.0

    def elapsed_s(self) -> float:
        return time.perf_counter() - self.started

    def spent_usd(self) -> float:
        return self.elapsed_s() / 3600.0 * self.hourly_usd

    def remaining_s(self) -> float:
        return max(0.0, self.total_s - self.reserve_s - self.elapsed_s())

    def affords(self, estimated_s: float) -> bool:
        return estimated_s <= self.remaining_s()


@dataclass
class CollectReport:
    """What the sweep actually managed to take."""

    run_id: int
    taken: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, int] = field(default_factory=dict)
    resumed: int = 0
    stages_completed: list[str] = field(default_factory=list)
    stages_cut: list[str] = field(default_factory=list)
    unavailable: dict[str, str] = field(default_factory=dict)
    """Stages that could not run for a reason other than budget or device capacity.

    Distinct from both: not "too expensive" and not "impossible on this GPU", but "this
    build of vLLM would not tell us". Carries the reason so the gap is diagnosable from
    the DB alone.
    """
    infeasible: dict[str, int] = field(default_factory=dict)
    """Points dropped because their KV footprint exceeds the device, per stage.

    Tracked separately from ``skipped`` (which means "ran out of budget"): a budget skip
    is recoverable by paying more, an infeasible point is not measurable on this device at
    all and never will be.
    """
    worst_prediction_error: float = 0.0
    worst_point: tuple[int, int] = (0, 0)

    def summary(self) -> str:
        lines = [f"run {self.run_id}"]
        for stage, n in self.taken.items():
            cut = self.skipped.get(stage, 0)
            suffix = f", {cut} skipped for budget" if cut else ""
            lines.append(f"  {stage:10} {n:4d} points{suffix}")
        if self.resumed:
            lines.append(f"  resumed: {self.resumed} points already in the DB were skipped")
        if self.infeasible:
            detail = ", ".join(f"{s}: {n}" for s, n in self.infeasible.items())
            lines.append(f"  dropped, exceeds device KV capacity: {detail}")
        for stage, why in self.unavailable.items():
            lines.append(f"  {stage} UNAVAILABLE: {why}")
        if self.stages_cut:
            # Naming what was NOT measured is the point -- a silent cap reads as
            # "covered everything" when it did not.
            lines.append(f"  NOT MEASURED (budget): {', '.join(self.stages_cut)}")
        lines.append(
            f"  worst prediction error: {self.worst_prediction_error * 100:.1f}% at "
            f"batched={self.worst_point[0]} kv={self.worst_point[1]}"
        )
        return "\n".join(lines)


# -- the sweep ---------------------------------------------------------------------------


def _cfg(model: ModelSpec, kv_dtype: str, tp: int = 1) -> DeployConfig:
    return DeployConfig(
        tp_size=tp,
        max_num_seqs=512,
        max_num_batched_tokens=16384,
        dtype="bf16",
        kv_dtype=kv_dtype,
        gpu_memory_utilization=0.90,
        enable_prefix_caching=False,
        proposer="off",
        num_speculative_tokens=0,
    )


def predict_step_s(
    model: ModelSpec, device: DeviceSpec, *, batched_tokens: int, kv_tokens: int, kv_dtype: str
) -> float:
    """specsim's own prediction for an operating point, used two ways.

    As a sanity check against the measurement, and as the time estimate the budget guard
    plans with -- the tool predicting how long it will take to measure itself.
    """
    cfg = _cfg(model, kv_dtype)
    sm = target_step_model(model, device, cfg)
    return baseline_step_time(
        sm, max(1, batched_tokens), max(1, kv_tokens // max(1, batched_tokens)),
        model=model, device=device, cfg=cfg,
    ).mean


KV_CAPACITY_SAFETY = 0.95
"""Fraction of the conservative KV-capacity estimate a timing point may occupy.

Below 1.0 because vLLM needs free blocks to schedule at all, and because the capacity
estimate inherits ACTIVATION_REL_UNCERTAINTY. The low end of the interval is used, not
the mean: overestimating capacity produces a silently wrong measurement, while
underestimating it only drops a point.
"""


def kv_capacity_tokens(model: ModelSpec, device: DeviceSpec, kv_dtype: str) -> float:
    """Largest KV footprint, in tokens, that fits on one GPU at this configuration."""
    from specsim.cost.memory import compute_budget

    return compute_budget(model, device, _cfg(model, kv_dtype)).max_kv_tokens.lo


def _decode_points(
    batches: Sequence[int], contexts: Sequence[int], kv_dtypes: Sequence[str]
) -> Iterator[tuple[int, int, str]]:
    for kv_dtype in kv_dtypes:
        for batch in batches:
            for ctx in contexts:
                yield batch, ctx, kv_dtype


def collect(
    backend: Backend,
    db: ProfileDB,
    *,
    run_id: int,
    model: ModelSpec,
    device: DeviceSpec,
    budget: BudgetGuard,
    kv_dtypes: Sequence[str] = ("bf16",),
    order: Sequence[Stage] = DEFAULT_ORDER,
    verbose: bool = True,
) -> CollectReport:
    """Run the sweep, most-valuable stage first, stopping when the budget says so."""
    report = CollectReport(run_id=run_id)
    already = db.completed_points(run_id)

    def note(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    def record(
        kind: SampleKind, batch: int, kv_tokens: int, kv_dtype: str, timing_median: float,
        p10: float, p90: float, n_steps: int, holdout: bool,
    ) -> None:
        predicted = predict_step_s(
            model, device, batched_tokens=batch, kv_tokens=kv_tokens, kv_dtype=kv_dtype
        )
        db.add_step_sample(
            run_id,
            StepSample(
                kind=kind, tp_size=1, kv_dtype=kv_dtype, batched_tokens=batch,
                kv_tokens=kv_tokens, n_steps=n_steps, median_s=timing_median,
                p10_s=p10, p90_s=p90, predicted_s=predicted, holdout=holdout,
            ),
        )
        err = abs(timing_median - predicted) / timing_median if timing_median > 0 else 0.0
        if err > report.worst_prediction_error:
            report.worst_prediction_error = err
            report.worst_point = (batch, kv_tokens)
        report.taken[kind] = report.taken.get(kind, 0) + 1
        note(
            f"    b={batch:<4} kv={kv_tokens:<8} {kv_dtype:<5} "
            f"measured {timing_median * 1e3:8.3f} ms  predicted {predicted * 1e3:8.3f} ms  "
            f"({(timing_median - predicted) / predicted * 100:+6.1f}%)"
        )

    # An engine is built with one KV dtype and keeps it for its lifetime. Sweeping a
    # dtype it is not running would file every one of those points under a cache format
    # that was never used -- and fp8 halves the bytes per token, so c_kv differs by about
    # 2x between them. Refuse rather than mislabel; to cover both, call collect once per
    # dtype with a backend built for each, which the resume logic already supports.
    engine_dtype = getattr(backend, "kv_dtype", None)
    if engine_dtype is not None:
        wrong = [d for d in kv_dtypes if d != engine_dtype]
        if wrong:
            raise ValueError(
                f"backend is running kv_dtype={engine_dtype!r} but the sweep was asked "
                f"for {wrong!r}. Those points would be recorded under a cache format the "
                f"engine never used. Build one backend per dtype and call collect for "
                f"each."
            )

    # Hand the backend the capacity the collector believes in, so its single-wave guard
    # does not have to read a vLLM internal (D-016).
    if hasattr(backend, "kv_capacity_tokens"):
        backend.kv_capacity_tokens = int(
            KV_CAPACITY_SAFETY * kv_capacity_tokens(model, device, kv_dtypes[0])
        )

    for position, stage in enumerate(order):
        note(f"\n[{stage.name}] {stage.rationale}")
        cut = False

        if stage in (FIT, HOLDOUT):
            holdout = stage is HOLDOUT
            batches = HOLDOUT_BATCHES if holdout else FIT_BATCHES
            contexts = HOLDOUT_CONTEXTS if holdout else FIT_CONTEXTS
            dtypes = ("bf16",) if holdout else kv_dtypes
            for batch, ctx, kv_dtype in _decode_points(batches, contexts, dtypes):
                kv_tokens = batch * (ctx + GEN_TOKENS // 2)
                key = ("decode", 1, kv_dtype, batch, kv_tokens)
                if key in already:
                    report.resumed += 1
                    continue
                # A point whose KV does not fit is not a slow point, it is a different
                # point: vLLM admits as many sequences as it has blocks for and runs the
                # rest in later waves, so the wall time divides out to a step time for a
                # batch smaller than the one requested -- recorded under the label of the
                # batch we asked for. That silently corrupts c_compute. Four of the 36
                # fit points exceed even an H100's KV capacity at this model, so this is
                # not a fallback-device concern (D-015).
                if kv_tokens > KV_CAPACITY_SAFETY * kv_capacity_tokens(model, device, kv_dtype):
                    report.infeasible[stage.name] = report.infeasible.get(stage.name, 0) + 1
                    note(f"    b={batch:<4} kv={kv_tokens:<8} {kv_dtype:<5} "
                         f"SKIPPED: exceeds KV capacity, would measure a smaller batch")
                    continue
                est = predict_step_s(
                    model, device, batched_tokens=batch, kv_tokens=kv_tokens, kv_dtype=kv_dtype
                ) * (GEN_TOKENS + 1) * 2  # two generate calls for the difference
                if not budget.affords(est):
                    report.skipped[stage.name] = report.skipped.get(stage.name, 0) + 1
                    cut = True
                    continue
                t = backend.time_decode_step(batch=batch, prompt_len=ctx, gen_tokens=GEN_TOKENS)
                record("decode", batch, kv_tokens, kv_dtype, t.median_s, t.p10_s, t.p90_s,
                       t.n_steps, holdout)

        elif stage is PREFILL:
            for chunk in PREFILL_CHUNKS:
                for prefix in PREFILL_PREFIXES:
                    key = ("prefill", 1, kv_dtypes[0], chunk, prefix)
                    if key in already:
                        report.resumed += 1
                        continue
                    est = predict_step_s(
                        model, device, batched_tokens=chunk, kv_tokens=prefix,
                        kv_dtype=kv_dtypes[0],
                    ) * 4
                    if not budget.affords(est):
                        report.skipped[stage.name] = report.skipped.get(stage.name, 0) + 1
                        cut = True
                        continue
                    t = backend.time_prefill_step(chunk_tokens=chunk, prefix_len=prefix)
                    record("prefill", chunk, prefix, kv_dtypes[0], t.median_s, t.p10_s,
                           t.p90_s, t.n_steps, False)

        elif stage is KV_BLOCKS:
            # No traffic: the number is on the startup banner. Cost is the relaunches,
            # which is why this is folded in rather than given its own session.
            from specsim.cost.memory import compute_budget

            for seqs, tokens, util in KV_BLOCK_CONFIGS:
                if not budget.affords(180.0):
                    report.skipped[stage.name] = report.skipped.get(stage.name, 0) + 1
                    cut = True
                    continue
                cfg = DeployConfig(
                    tp_size=1, max_num_seqs=seqs, max_num_batched_tokens=tokens,
                    dtype="bf16", kv_dtype=kv_dtypes[0], gpu_memory_utilization=util,
                    enable_prefix_caching=False, proposer="off", num_speculative_tokens=0,
                )
                predicted = compute_budget(model, device, cfg).num_kv_blocks.mean
                try:
                    observed = backend.num_gpu_blocks
                except RuntimeError as exc:
                    # This stage, alone in the sweep, needs a number that lives behind a
                    # vLLM attribute path -- and under the multiprocess engine it may not
                    # be readable from this process at all. Losing it must cost this
                    # stage, not the run: fit and holdout are worth more and have already
                    # completed by the time we get here. Reported, never silent.
                    note(f"    kv_blocks unavailable: {exc}")
                    report.unavailable[stage.name] = str(exc)
                    break
                db.add_kv_blocks(
                    run_id, tp_size=1, kv_dtype=kv_dtypes[0], max_num_seqs=seqs,
                    max_num_batched_tokens=tokens, gpu_memory_utilization=util,
                    num_gpu_blocks=observed, block_size=16, predicted_blocks=predicted,
                )
                report.taken["kv_blocks"] = report.taken.get("kv_blocks", 0) + 1
                note(
                    f"    seqs={seqs:<4} tok={tokens:<6} util={util}  "
                    f"observed {observed:>7} blocks  predicted {predicted:>9.0f}  "
                    f"({(observed - predicted) / predicted * 100:+6.1f}%)"
                )

        elif stage is REJECTION:
            for batch in REJECTION_BATCHES:
                for k in REJECTION_KS:
                    batched = batch * (k + 1)
                    kv_tokens = batch * 512
                    key = ("verify", 1, kv_dtypes[0], batched, kv_tokens)
                    if key in already:
                        report.resumed += 1
                        continue
                    est = predict_step_s(
                        model, device, batched_tokens=batched, kv_tokens=kv_tokens,
                        kv_dtype=kv_dtypes[0],
                    ) * (GEN_TOKENS + 1) * 2
                    if not budget.affords(est):
                        report.skipped[stage.name] = report.skipped.get(stage.name, 0) + 1
                        cut = True
                        continue
                    t = backend.time_decode_step(
                        batch=batched, prompt_len=512, gen_tokens=GEN_TOKENS
                    )
                    record("verify", batched, kv_tokens, kv_dtypes[0], t.median_s,
                           t.p10_s, t.p90_s, t.n_steps, False)

        if cut:
            # Stop the whole sweep, do not fall through to later stages.
            #
            # Stages are ordered by value, so anything after this one is by construction
            # less useful than what was just skipped. Continuing would let a cheap
            # low-value stage complete while a more valuable one stayed unmeasured --
            # which is exactly the outcome the ordering exists to prevent, and is what
            # this code did before test_budget_guard_cuts_the_last_stage_first caught it.
            report.stages_cut.extend(s.name for s in order[position:])
            note(
                f"  [{stage.name}] OUT OF BUDGET -- ${budget.spent_usd():.2f} spent, "
                f"{budget.remaining_s() / 60:.1f} min left. Stopping; "
                f"{len(order) - position} stage(s) unmeasured."
            )
            break
        report.stages_completed.append(stage.name)

    return report
