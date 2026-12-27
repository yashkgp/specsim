# Improvements

The first section tracks measurement quality and changes that can be
designed locally. Later sections describe follow-up hardware experiments
and the evidence needed to support broader claims.

Cross-references: `VALIDATION.md` "where specsim is wrong" (items 1–13), `DECISIONS.md`
D-001 to D-020.

---

## 1. Measurement quality

### 1.1 Redesign the rejection-sampler experiment

Older sweeps timed plain decode calls at inflated batch sizes and labelled
them `verify`. The bundled database retains the original 11 rows. Those rows
also used the original batch to estimate KV traffic after the batch changed.
They cannot validate rejection cost or safely join the decode fit as recorded.

The collector no longer generates those rows. A real experiment needs two
engines with identical token counts and speculation enabled on one. Until
then `REJECTION_SAMPLER_COST_PER_TOKEN_S` remains derived.

### 1.2 `c_compute`'s interval spans a factor of two

| | measured | 90% interval |
|---|---|---|
| `c_compute` | 3.4122e-05 s/token | [2.289e-05, **4.536e-05**] |

The fit is being honest — decode points give almost no leverage on a token-linear term,
because decode is memory-bound and the GEMM hides behind the weight read (D-019, finding 3).
The fix is not a better optimiser, it is points where compute is *not* hidden.

The leverage is in the **prefill** stage, and only there. Its 15 points span
`batched_tokens` 512–8192, against a decode grid that stops at 256 — a 32× extension of the
range, on exactly the axis `c_compute` multiplies. None of them currently enter the linear
fit, which consumes `kind="decode"` alone.

The obstacle is real rather than clerical: a prefill step and a decode step do not share
`c_fixed`, and prefill attention is quadratic within a chunk, so this is a joint fit with a
shared compute term rather than one more row in the design matrix. That is a genuine piece
of modelling work — and still cheaper than any measurement, since the points are bought.

Expect the interval to tighten before any new GPU time is bought. If it does not, that is
itself a finding worth recording.

### 1.3 Measure KV capacity across multiple engine launches

The collector now records the live engine settings once and skips that row
on resume. The next experiment needs a fresh engine at each token budget and
memory utilization. The six historical rows provide only one observation.

### 1.4 Replicate the screened fit

The profiler now warms up before the first timed decode and reports training
points below the estimated dense weight-read time. `specsim replay` shows both
fits on the original L40S data. [The methodology](VALIDATION.md#reproduce-the-fit)
explains the assumptions. Repeat the test on a new sweep to see if the first
point is still unusually fast.

### 1.5 Smaller things in the same class

- The shipped DB has **zero acceptance rows**, and nothing in the DB says whether the probe
  ran and failed or never ran at all. The failure path records `acceptance_error` into the
  JSON summary, which is not part of the artifact. A run's artifact should carry its own
  failures — that is the whole argument of D-013 applied to the probe.
- `FakeBackend` models arithmetic, not finite memory, so it is structurally blind to the
  entire class of bug D-015 caught by hand. Giving it a memory budget it can exceed would
  have caught that one in CI.

---

## 2. Cheap — single-digit dollars of GPU

### 2.1 Interval calibration is still untestable, and the price is known

Twelve informative points with zero misses is what correctly calibrated 90% intervals
produce **28% of the time**. The test cannot yet separate "well calibrated" from "far too
wide", which is why `VALIDATION.md` lists the 0.85–0.95 target as not claimed.

Roughly **100 held-out points** would put a usable interval on the coverage figure itself.
At L40S rates that is about **$2** — the single cheapest way to convert a not-claimed row
into a claimed one, and it needs no hardware specsim has not already rented.

### 2.2 Prefill has no held-out set

All 15 prefill points were spent backing out the compute term. None were held out, so the
spec's ≤8% prefill MAPE target stays unclaimed while the decode half is met at 2.00%.
Holding out a third of a slightly larger prefill grid closes this. Minutes of GPU time.

### 2.3 A second device would turn two points into a trend

The most-cited result in this repo — HBM efficiencies moving in *opposite* directions
between H100 and L40S — rests on **one third-party device and one measured device**. Two
points establish that a scalar correction cannot exist. They do not establish what does.

An A100 or an L4 sweep would say whether the weight-read term genuinely favours smaller
memory systems or whether the L40S is idiosyncratic. Both are cheap and, unlike the H100,
actually rentable.

---

## 3. The expensive one: an actual H100

Every coefficient specsim *ships* describes an H100 and none has been measured. This is
`VALIDATION.md` item 1 and it has not moved.

The blocker was never budget — it was capacity. `p5.4xlarge` returned
`InsufficientInstanceCapacity` in all 19 availability zones across six regions, spot
placement scores were 1/10 everywhere, and Capacity Blocks were gated on organisation
verification (D-014). The harness in `scripts/aws/` is finished and proven; it needs a
machine to point at.

Realistic routes, cheapest first: a Capacity Block reservation once org verification
clears; a non-AWS provider (Lambda, RunPod, Together) — the harness assumes the AWS control
plane and would need a provider shim, which is the actual work; or a donated run from
someone who already has one, which is why `README.md` names an H100 profile DB as the
single highest-value contribution.

What it would buy is unambiguous: the shipped constants stop being `THIRD_PARTY`, the
`--allow-analytic` refusal narrows to genuinely unknown hardware, and the transfer question
gets asked in the direction that matters (H100 → L40S rather than the reverse).

---

## 4. The claim with the weakest evidence

**`crossover_qps` in the draft-model regime has never been validated, and it is the most
load-bearing thing specsim says.**

The reasoning is sound and deliberate (D-010): a separate draft model's weights and KV cache
are subtracted from the target's KV blocks, preemption rises, and speculation can go
net-negative. specsim reports crossover only in that regime, and refuses to claim it for
head-style proposers — precisely because SpecDecode-Bench measured EAGLE staying
net-positive through batch 128 and a universal crossover claim would contradict published
measurement.

But **no published measurement isolates the draft-model regime either**, so the row sits in
"not claimed" with no path to being claimed from the literature. The memory arithmetic
underneath it is now validated to 0.84% on real hardware, which is genuine support for the
mechanism — it is not support for the crossover QPS the tool prints.

Validating it needs a `proposer="draft"` sweep with preemption counted directly, at
concurrency high enough to reach contention. That is a real experiment, not a re-analysis,
and it should be designed before it is funded. Until then the honest position is the current
one, and this section exists so the gap is not mistaken for an oversight.

---

## 5. Scope the tool does not cover

Ordered by how often the omission will actually bite a user.

| Gap | Current state | What closing it needs |
|---|---|---|
| **tp > 1 collectives** | `α + β·n` fitted to published NCCL numbers, never measured | A multi-GPU node; every `--gpus > 1` recommendation rests on this |
| **Compute/collective overlap** | the spec's own uncalibrated `0.85` default (`COMPUTE_COLLECTIVE_OVERLAP_EFFICIENCY`) | Same node; a single measured factor retires a guess that touches every TP config |
| **Prefix-cache hit rate** | a user-supplied constant that does not drift with the trace | Modelling reuse in the workload replay |
| **MoE routing** | assumed uniform, warned about in output | Expert-load skew; the busiest expert sets the step time, not the mean |
| **Disaggregated prefill/decode** | not modelled at all | AIConfigurator does this; it is a real and growing deployment shape |
| **Multi-node, PP, EP** | declared non-goals | A different cost model, not an extension of this one |
| **Backends beyond vLLM** | extensible by design, only vLLM implemented | SGLang and TensorRT-LLM have different schedulers, so the replica is the work |

The first two share a blocker — one multi-GPU node — and together they are the largest
untested surface in the tool. Everything specsim says about `--gpus 4` currently rests on
two uncalibrated numbers.

---

## 6. Product and adoption

- **Publish `specsim-vllm` to PyPI.** The development version installs from a checkout.
- **The vLLM pin.** The replica targets 0.27.1. CI annotates the gap on
  every push so it cannot become an oversight (D-008), but bumping means re-reading
  `vllm/v1/core/sched/scheduler.py` and regenerating the flag-schema snapshot. Deliberate
  work, not a version chase.
- **Five bundled model configs, five devices.** Broadening is cheap for models (a vendored
  `config.json` and a family parser) and expensive for devices, because a device without an
  operator table only ever earns a refusal.
- **Acceptance profiles exist for two proposers.** MTP and draft-model have cost structures
  in `proposers.py` and no measured acceptance curve behind them.
- **A contributed-DB path that is real.** The README invites profile DBs; CI checks `meta`
  completeness. It has never been exercised by a stranger, and the first contributor will
  find whatever is wrong with it.
- **Stabilise the `--json` schema** before anyone builds on it. It is currently whatever
  `advice_to_dict` happens to emit.

---

## 7. Deliberately not planned

Listed so their absence reads as a decision rather than a gap — the same discipline as the
README's non-goals.

- **A web UI or hosted service.** The output is a flag string. A CLI is the right shape, and
  a hosted version would need to promise availability nobody here can honour.
- **Training-side or fine-tuning simulation.** Different physics, different audience.
- **Auto-tuning against a live server.** specsim answers *before* you deploy; a tool that
  needs your deployment running has already lost the argument to just benchmarking it.
- **Dropping the refusal path once more devices are measured.** The refusal is the product,
  not scaffolding to be removed when the tables fill in.
- **Predicting model quality effects of quantization.** This is a performance tool. fp8 KV
  changes accuracy; specsim will not have an opinion on how much.

---

## Suggested order

1. Validate the joint prefill/decode model in §1.2 on separate holdouts.
2. Repeat the L40S sweep with warm-up, prefill holdouts and more decode samples.
3. Check KV capacity over several fresh launches before broadening device support.
4. Collect independent H100 and multi-GPU measurements when hardware is available.
