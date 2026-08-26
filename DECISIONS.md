# Decisions

Deviations from the V1 spec, and the reasoning behind every non-obvious choice. The spec
requires that deviations be recorded here rather than made silently.

---

## D-001 — Scope: recommender, not full simulator

**Spec §0 asks for the full six-week build. V1 ships the sharp version instead.**

The spec's own first principle is "the product is the recommendation, not the simulator."
Taken seriously, and combined with D-006 (no GPU), that argues for building the
recommendation path end-to-end at full rigour rather than the full operator-profiling
apparatus at low rigour. Every module in the spec's §1 layout exists except the two that
require hardware (D-007).

## D-002 — CI propagation is approximate, and deliberately so

Component errors are treated as independent: half-widths combine in quadrature for sums,
linearly for scalar products, and in relative quadrature for ratios and products of
uncertain quantities. Composite fidelity and provenance are `max()` of components.

**This is not rigorous.** Operator times within a single step are positively correlated
(same clocks, same thermal state, same memory pressure), so quadrature under-states the
true interval for a sum of many operators. A correlated model would need a covariance
structure we have no data to estimate. The consequence is that specsim's intervals are, if
anything, too tight on step time — which is exactly what the CI-calibration row in
[VALIDATION.md](VALIDATION.md) measures. If coverage comes in below 0.85, this decision is
the first suspect.

Intervals are stored as absolute `(lo, mean, hi)` rather than a half-width because Wilson
intervals on acceptance probabilities are genuinely asymmetric near 1.0, and symmetrising
early discards the asymmetry we want to report.

## D-003 — `Provenance` added alongside `Fidelity`

The spec defines a four-tier `Fidelity` enum where `MEASURED` means "exact profiled point."
With no GPU, specsim has no self-profiled points at all, so `MEASURED` alone would let a
number fitted to someone else's published H100 result print identically to one we measured.
That is precisely the kind of quiet overclaim the spec's principle 2 exists to prevent.

`Provenance` (`SELF_MEASURED` / `THIRD_PARTY` / `VENDOR_SPEC` / `DERIVED`) is therefore a
second, orthogonal axis. `Estimate.is_trustworthy` requires *both* fidelity ≤ INTERPOLATED
and provenance ≤ THIRD_PARTY. Every `THIRD_PARTY` estimate must carry a citation key
resolving to [CITATIONS.md](CITATIONS.md); the constructor enforces this.

## D-004 — SpecDecode-Bench data is fetched, never vendored

`github.com/SpecDecode-Bench/simulator` ships exactly the per-position acceptance traces
specsim needs for validation (`data/llama3.1-8B/combined_{gsm8k,instructcoder,sharegpt,
cnn}.jsonl`). **That repository has no LICENSE file**, so its contents are all rights
reserved by default and cannot be redistributed inside an Apache-2.0 repo.

`specsim validate` therefore fetches it at run time into a user-level cache
(`~/.specsim/cache/`), and `validate/golden/` holds only *citations and expected values* —
numbers we assert against, not copies of their data. Validation tests that need the traces
are marked `@pytest.mark.network` and skip cleanly when offline, so CI without network
still runs everything else.

Their companion fork `github.com/SpecDecode-Bench/vllm` *is* Apache-2.0, so profiling
instrumentation there may be adapted with attribution.

## D-005 — Novelty claims corrected against the 2026 literature

The spec (§5.4, §5.5) presents load-dependent optimal `k` as a specsim finding and
proposes it as an upstream vLLM PR. Both premises are stale:

1. **vLLM already ships the mechanism.** `num_speculative_tokens_per_batch_size` inside
   `--speculative-config` takes exactly the `[start_bs, end_bs, optimal_K]` table the spec
   proposes to discover, with `K=0` disabling speculation for a range
   (`vllm-dynamic-sd`).
2. **The finding itself is published.** SpecDecode-Bench (`specdecode-bench`) reports that
   acceptance length varies markedly across positions, requests and datasets, and that
   verification dominates execution. SDSL, Nightjar and DSDE cover load-dependent `k`
   directly.

specsim's contribution is restated accordingly: **vLLM's documentation gives an example
table and no methodology for choosing the numbers.** specsim computes the table. The README
launches on that, not on the curve.

## D-006 — No self-measured data; refusal is the default (partly superseded by D-014)

**Superseded in one respect only.** A $20 budget later bought forty minutes of L40S time,
so the `SELF_MEASURED` tier is no longer empty. Everything else below still holds: no
H100 was obtainable, so every coefficient specsim *ships* is still third-party, and
refusal is still the default on uncalibrated hardware. The original reasoning follows.

Built on macOS/arm64 with no GPU and, by explicit choice, no GPU spend. Consequences:

- The spec's §3.2 operator profiling and §9 sweep (20–30 h on 8×H100, £400–700) are not
  performed.
- Only H100 SXM has a literature-backed operator table. **Every other device refuses**
  unless `--allow-analytic`, which stamps every output line `LOW CONFIDENCE`.
- The spec's P0 target "recommended config within 5% of measured best" **is not claimed**,
  because we have no measured best of our own to compare against. Neither are the
  step-time MAPE rows. [VALIDATION.md](VALIDATION.md) states this in those words rather
  than quietly omitting the rows.

This is the spec's principle 3 ("never silently extrapolate to unmeasured hardware") taken
to its logical end. The discipline is the selling point, not an apology.

## D-007 — the profile layer (superseded: now built)

**Original decision.** `profile/collect.py` and `acceptance_probe.py` both require a GPU.
Writing them untested would produce exactly the "TODO-style placeholder" the spec forbids
as fake completion, so they were absent, and this entry recorded that they were the first
thing to write when hardware existed.

**Superseded 2026-08-24.** They are built, along with `profile/db.py`, `profile/fit.py`
and `profile/backend.py` — written *before* renting anything, because at London
p5.4xlarge rates (\$8.944/h) debugging a harness on the instance costs about 15c/minute.

The original objection is answered by architecture rather than by waiting. Everything
testable without CUDA sits behind `FakeBackend`, which synthesises step times from known
ground-truth coefficients so the fit can be asserted to *recover* them. The part that
genuinely cannot be tested here — talking to vLLM — is squeezed into two methods that use
only the public `LLM.generate` API and a prefill-cancelling subtraction, never engine
internals, so it survives point releases.

Writing it first paid for itself twice before any instance existed; see D-013.

## D-008 — Scheduler replica: behavioural, not line-by-line

`sched/vllm_v1.py` replicates vLLM **v0.27.1**'s single token-budget scheduling loop and
its documented behaviours: chunked prefill mixed with decodes, continuous-batching
admission, block-aligned prefix-cache hashing, preemption with recompute-on-resume, and
`num_tokens = Σ(k+1)` on verify steps.

`vllm/v1/core/sched/scheduler.py` is ~143 KB. We do not claim a line-by-line
reimplementation of it, and saying we did would be the easiest thing in this repo to
disprove. The replica is read *against* that source and pinned to the version; CI warns
when the installed vLLM's major/minor differs.

## D-009 — `hourly_cost_usd` is a street price, not a fact

Device hourly costs drive the `$/M tokens` objective and vary by provider, region,
commitment and week. They are recorded as datasheet-adjacent `VENDOR_SPEC` values with a
documented "as of" date and are overridable per-run. Cost *rankings* between configs are
far more stable than absolute cost, which is why the objective reports the Pareto frontier
rather than a single dollar figure.

## D-010 — Crossover is reported per-regime, never universally

The spec makes `crossover_qps` — "the lowest QPS at which spec decode is no longer better"
— the headline number. Published measurement constrains this: SpecDecode-Bench measures
EAGLE at 1.96x (B=1) decaying to 1.21x (B=128) on H100, **diminishing but never
net-negative** across their whole tested range.

So a tool that announced a low-QPS net-negative crossover for EAGLE-style proposers would
be contradicting the best available measurement. specsim therefore separates two claims:

- **"optimal k decays"** — well-supported, applies broadly, drives the emitted table.
- **"turn it off entirely"** — asserted only in the regime SpecDecode-Bench did not
  isolate: `proposer="draft"`, where a separate draft model's weights *and* KV cache are
  subtracted from the target's KV blocks, raising preemption. `crossover_qps` returns a
  regime label alongside its estimate and declines to claim net-negative for head-style
  proposers outside memory pressure.

## D-011 — Private until validated; the README banner is the gate (gate met)

The repository was private. It goes public only when [VALIDATION.md](VALIDATION.md) has
real numbers and its "Where specsim is wrong" section is written — mirroring the spec's own
kill criteria. Until then the README carries a pre-validation banner and its example output
is labelled a format illustration.

**Status: gate met.** VALIDATION.md carries two out-of-sample published anchors at +4.1%
and +4.0%, thirteen "where specsim is wrong" entries, and a self-measured section. The
banner and the format-illustration labels are gone because the output blocks are now pasted
from the current binary. What going public then required in its own right — an audit of
history rather than of `HEAD` — is D-020.

**Kill criterion, decided in advance:** if specsim cannot reproduce SpecDecode-Bench's
speedup-vs-batch curve within 15%, all accuracy claims are dropped, the repo is reframed as
an analysis and flag-generation tool, and the
`num_speculative_tokens_per_batch_size` generator stands as the standalone contribution.
That is still a useful outcome and is not a failure to hide.

## D-012 — Distribution name is `specsim-vllm`

`specsim` on PyPI is taken (v1.0.0, "Quick simulations of fiber spectrograph response"), so
the spec's promised `pip install specsim` is unavailable. The distribution is
`specsim-vllm`; the import name, module paths and CLI stay `specsim`, so the spec's §1
layout is unchanged.

## D-013 — two defects found by building the harness before renting the GPU

Both were found on synthetic data, and both would have produced confident, wrong numbers
on real hardware.

**Ordinary least squares gave 28% coverage for a nominal 90% interval.** Step-time noise
is multiplicative — a percentage jitter, not a fixed number of microseconds — so absolute
error scales with the step time, and across the sweep grid sigma spans about 16x between
the smallest and largest operating point. OLS assumes one common variance, which makes the
standard error on `c_kv` (estimated mostly from the long-context, high-error points) far
too small. `profile/fit.py` now does two-pass weighted least squares with `w = 1/yhat^2`,
which brings coverage to 88% against a nominal 90%.

**Clock locking is a correctness requirement, not a time-saver.** It was originally
adopted to skip per-point thermal settling and save about 23 minutes of metered time.
Simulating a slow drift instead shows 90% intervals covering roughly 14% of the time —
drift does not widen the error bars, it invalidates them. `UNLOCKED_CLOCK_CI_WIDENING`
= 1.5 recovers only about a third of the shortfall. See the warning on that constant.

A third, cheaper bug: the budget guard originally let a cut in one stage fall through to
later ones, so a sweep could come home with the least valuable data (`rejection`) and a
hole where more valuable data should be (`kv_blocks`). Stages are value-ordered, so a cut
now stops the sweep and every remaining stage is reported as unmeasured.

## D-014 — the self-measured tier is L40S, not H100, because no H100 exists to rent

The plan (D-006) assumed no GPU at all. A $20 budget made one available, so the goal became
the smallest useful `Provenance.SELF_MEASURED` set: a Tier-A sweep on one H100, chosen
specifically because SpecDecode-Bench's published coefficients (`specdecode-bench` in
CITATIONS.md) are H100 numbers, and a cross-check only means something on the same silicon.

**There is no H100 to rent.** `p5.4xlarge` — the single-H100 SKU, GA since August 2025 — is
offered in 19 availability zones across six regions on this account. On 2026-08-26 every
one of them returned `InsufficientInstanceCapacity` on two separate passes 10 minutes
apart, including all 13 US zones, where the on-demand P quota is 768 vCPUs against the 16
the instance needs. Spot placement scores were 1/10 in every zone. Capacity Blocks, the
guaranteed-capacity path, are unavailable: the organisation's management account is pending
verification. This is not a quota problem, a permissions problem or a regional problem, and
no amount of retrying inside a $20 budget fixes it.

So the measured device is the L40S (`g6e.*`, one L40S 48GB per instance, $1.86–$3.00/h).
What that changes:

- **What it establishes.** `l40s.yaml` is datasheet-only today, as are four of specsim's
  five devices. A sweep there produces genuinely self-measured `c_fixed`, `c_kv` and
  `c_compute`, the efficiency factors backed out of them, `PER_STEP_OVERHEAD_S` for this
  vLLM version, and an activation constant to check `ACTIVATION_BYTES_PER_TOKEN_PER_HIDDEN`
  against — the memory model's declared soft spot. It also exercises the whole profile
  layer against real hardware for the first time.
- **What it cannot establish.** Nothing about the H100. The three efficiency constants in
  `constants.py` stay `THIRD_PARTY`, calibrated against SpecDecode-Bench and not confirmed
  by us. Applying L40S-measured efficiencies to an H100 is exactly the extrapolation those
  constants' docstrings warn against, and specsim must not do it.
- **What it means for the claim.** VALIDATION.md's "every non-H100 device is datasheet-only"
  becomes false for one device, and the H100 row stays third-party. The two must be reported
  separately; a single "self-measured" banner over both would be the precise dishonesty the
  provenance axis exists to prevent.

Retrying for an H100 later is worth doing, and the launcher tries every H100 zone before
falling back, so it costs nothing to leave in place.

## D-015 — the sweep grid asked for points no single GPU can hold

Found while checking whether an H100-sized grid was safe to run on the smaller fallback
device. It was not safe on either.

`FIT_BATCHES` reaches 256 and `FIT_CONTEXTS` reaches 8192, so the largest point requests
256 x 8224 = 2.1M tokens of KV cache — about 276 GB at Llama-3.1-8B's 128 KiB per token.
An H100 80GB holds roughly 410k tokens after weights and activations. Four of the 36 bf16
fit points, and one of the 12 holdout points, exceed that. On the L40S it is six and three.

The failure mode is the dangerous kind. `LLM.generate` accepts any number of prompts and
admits as many as it has blocks for, running the rest in later waves. Nothing raises. The
wall time divided by `GEN_TOKENS - 1` is then a step time for whatever batch actually ran
concurrently, stored under the label of the batch that was requested. `c_compute` is fitted
against `batched_tokens`, so mislabelled large-batch points bias precisely the coefficient
the largest points are there to determine.

`FakeBackend` cannot catch this: it synthesises a time for any (batch, kv) pair, because it
models arithmetic rather than a device with finite memory. This is the first defect in the
profile layer that a fake backend was structurally unable to find, which is worth
remembering — the harness proved three things before this and none of them were about
capacity.

Two guards, deliberately redundant:

- `collect` consults specsim's own memory model and drops any point above
  `KV_CAPACITY_SAFETY` (0.95) of the *low* end of the KV-capacity estimate. The low end,
  because overestimating capacity yields a silently wrong measurement while underestimating
  it only costs a data point. Drops are counted in `SweepReport.infeasible`, separately
  from budget skips: a budget skip is recoverable by paying more, an infeasible point is
  not measurable on that device at all.
- `VllmBackend._require_single_wave` refuses a point that exceeds `max_num_seqs` or vLLM's
  reported block count, so a filtering mistake fails loudly instead of returning a number.

The grid keeps the oversized points rather than trimming them: they are feasible on larger
devices, and which points survive is a property of the device being measured, not of the
grid. Both counts appear in the sweep summary so a DB never implies coverage it lacks.

## D-016 — a safety check must not be able to crash the thing it protects

`VllmBackend._require_single_wave` (D-015) read `num_gpu_blocks` to decide whether a point
fits. That property walks a vLLM attribute path, and in v0.27.1 the path moved: the block
count is assigned inside `EngineCore._initialize_kv_caches`, which under the multiprocess
engine runs in a *different process* from the one holding the `LLM` object. It raised, as
it is designed to rather than return a plausible zero — and because the guard ran on every
timing point, the first point of the sweep killed the run.

The property is right to fail loudly. The guard was wrong to depend on it. Capacity is
something the collector already models, so the collector now hands the backend a number
and the backend checks only what it can know cheaply. A check that can crash its caller is
worse than no check.

Separately, the `kv_blocks` stage genuinely does need vLLM's own count — that is the whole
point of the stage, since it nets out the activation term. It now catches the failure,
records `CollectReport.unavailable[stage]` with the reason, and lets the sweep finish.
Stages are value-ordered, so by the time it runs, the fit and holdout are already banked;
losing the whole run to the fourth-most-valuable stage inverts that ordering just as surely
as the budget bug in D-013 did.

## D-017 — one engine, one KV dtype

The sweep looped its grid over `("bf16", "fp8")` while building a single engine with
`kv_dtype="fp8"`. A vLLM engine keeps its KV cache dtype for its lifetime, so every point
was measured under fp8 and half of them were recorded as bf16.

This is not cosmetic. fp8 KV is half the bytes per token, so it roughly doubles both the
cache capacity and the true `c_kv`. A consumer selecting the bf16 rows would get fp8
numbers, and half the metered sweep was spent re-measuring an identical condition under a
different label.

It surfaced from an arithmetic disagreement rather than an error: vLLM reported a KV cache
of 386,736 tokens where specsim's bf16 memory model predicted about 183k. A factor of two
is the signature of the dtype, and the model was right — it was being asked about the wrong
cache format.

`collect` now refuses any dtype the backend is not running, and the default is a single
`bf16` — bf16 because that is the format the published H100 coefficients specsim calibrates
against were measured at. Covering both dtypes honestly costs one engine start each, which
the resume logic already supports; it is not free, and pretending it was free is exactly
what produced the bad rows.

## D-018 — the first self-measured validation point came out of a failed run

Run 6 collected zero step samples: a guard crashed on its first timing point (D-016). Its
vLLM startup banner is still a measurement, though, and a useful one.

vLLM reported `GPU KV cache size: 386,736 tokens` for Llama-3.1-8B on one L40S 48GB at
`gpu_memory_utilization=0.90`, `max_num_seqs=256`, `max_num_batched_tokens=8192`. That run
was mistakenly using an fp8 KV cache (D-017), which is exactly half the bytes per token, so
the bf16-equivalent capacity is 193,368 tokens. `specsim.cost.memory.compute_budget`
predicts **191,745** for the same configuration.

**0.85% error**, on a device specsim has never run on, from a model whose declared soft
spot — `ACTIVATION_BYTES_PER_TOKEN_PER_HIDDEN` — carries a deliberate +/-30% band. The
observation sits inside the +/-1.4% interval the model itself quotes.

Two things this is and is not:

- It **is** a self-measured check of the memory model, at one configuration, on our own
  hardware. VALIDATION.md previously listed available-KV-blocks accuracy against published
  third-party startup logs with a 2% target; this is the same check at 0.85%, and
  `Provenance.SELF_MEASURED`.
- It is **not** a validation of the activation constant in isolation. The KV-block count
  nets weights, activations and non-torch overhead together, so a compensating pair of
  errors would look identical. That is exactly why the target was always the block count
  rather than the activation figure alone, and the caveat stands unchanged.

Worth recording how it was found: the factor-of-two disagreement between 386,736 and the
model's 183k reading was the *signal* that the dtype was wrong, not noise to be explained
away. Chasing it produced both D-017 and this number.

## D-019 — what the L40S sweep actually established

Run 8 returned a complete ProfileDB: 30 fit points, 9 holdout, 15 prefill, 11 verify, for
about $0.60 of metered time. Four results, in descending order of how much they change what
specsim may claim.

**1. The roofline decomposition holds on a device it was never calibrated on.** Held-out
MAPE 2.00% across a 25x range of batch and an 800x range of KV, with 9/9 interval coverage.
This is about specsim's *model*, not its constants, and it is the strongest evidence in the
repo that the three-term decomposition is physical rather than merely flexible.

**2. The efficiency factors do not transfer, and not uniformly.** `HBM_KV_READ_EFFICIENCY`
is 0.996 on H100 and 0.764 measured here — a 30% error in the term that dominates
long-context decode. But `HBM_WEIGHT_READ_EFFICIENCY` goes the *other* way, 0.815 to 0.920.
A single scalar "this device is x% of an H100" correction would be wrong in both directions
at once. `constants.py` always said applying these off-device was extrapolation; this is
the first measurement of how far off.

**3. `c_compute` fitted on decode points is not the tensor-core term.** Backing it out gave
471 TFLOPS on a 181 TFLOPS card. Decode is memory-bound, so GEMM time hides behind the
weight read and the additive model's token-linear coefficient becomes an effective marginal
cost rather than a FLOPs-derived one. The fit signalled this honestly — the interval spans a
factor of two — but nothing stopped the impossible number being reported, so
`back_out_efficiencies` now refuses any efficiency above 1.0. The compute term has to come
from prefill, where compute is not hidden; there it gives 150–210 TFLOPS against a 181
TFLOPS peak.

**4. `l40s.yaml` carried NVIDIA's with-sparsity FLOPS.** 362.05e12 where every other device
file uses dense, and `h100_sxm.yaml` even documents the trap. Corrected to 181.05e12,
confirmed three independent ways: 142 SMs × 512 FLOP/clk × 2.52 GHz = 183 TFLOPS from first
principles (and the instance reported exactly 2520 MHz when locking clocks); NVIDIA's dense
spec of 181.05; and the measurement itself, which is ~100% of dense and an implausible ~50%
of sparse. Every L40S roofline bound specsim had produced was 2x optimistic on compute.

Worth noting how 3 and 4 surfaced. Neither was an error message. Both came from an
arithmetic disagreement — an implied throughput above the speed of the hardware — being
treated as a fact to explain rather than a number to report. The same instinct produced
D-017 and D-018 from a factor-of-two gap in a log line.

---

## D-020 — going public meant rewriting history, not just editing files

Every decision above was made for a private repo. Making it public is a different threat
model, and three things that were harmless became not harmless.

**A code comment quoted an employer's internal IAM role name.** The comment made a good
point — a role name is a naming convention, not a permission boundary, and only a DryRun
settles which regions you can actually launch in — but it made that point by naming a
production role in someone else's AWS organisation. The reasoning is worth keeping and the
identifier is not, so the sentence was rewritten to say the same thing generically.

Deleting it from the working tree would have been theatre: the string sat in 14 commits,
11 of them already pushed. `git filter-branch` over all refs, then `refs/original` dropped,
reflogs expired and `gc --prune=now`, so the old objects are unreachable and will not
transfer on push. Two agent-harness state files (`.omc/state/...`) that had been committed
by accident were removed in the same pass. Verified after the fact by grepping every
reachable object, not by grepping the working tree — the working tree was never the
problem.

**Both AWS scripts defaulted `AWS_PROFILE_NAME` to `prod`.** In a private repo that is a
convenience. In a public one it is a script that creates GPU instances, or deletes
resources, against whatever account the string "prod" happens to resolve to on a stranger's
machine. `launch.sh` now refuses without an explicit profile; `teardown.sh` treats a
manifest with no recorded `PROFILE` as an error rather than falling back.

**The cost.** Rewriting history invalidates every commit SHA, including the one recorded in
the ProfileDB's `notes` column as the source of the sweep (`src=32957ea`, now `b53a3f9`).
That row was deliberately left as it was: a measurement artifact records what was true when
the measurement was taken, and editing it to agree with a rewritten history would make it
disagree with the run. The mapping is written down in the DB's own README instead.

The general shape, worth remembering for the next repo: a private repo accumulates
identifiers because nothing punishes it, and the audit that catches them has to run against
history rather than against `HEAD`.
