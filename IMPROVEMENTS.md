# Improvements

This is not a wish list. Every item below is something specsim is currently getting wrong,
leaving on the table, or claiming without enough evidence — each with the observation that
says so and an estimate of what fixing it costs.

Ordered by **evidence-per-dollar**, because that is the axis this project has been
optimising all along. The first section costs nothing: it is analysis of data already paid
for. The most valuable single item in the document is in section 1, not section 3.

Cross-references: `VALIDATION.md` "where specsim is wrong" (items 1–13), `DECISIONS.md`
D-001 to D-020.

---

## 1. Free — the data is already bought

Four defects that need no GPU, no spend, and no new measurement. Two of them concern
numbers already published in the README.

### 1.1 Eleven measured points sit unused, and the stage that produced them cannot do its stated job

`profile/collect.py` defines a `REJECTION` stage whose docstring says it "retires
`REJECTION_SAMPLER_COST_PER_TOKEN_S`". It ran, and the shipped DB holds **11 `kind="verify"`
samples** from it.

It cannot retire that constant. The stage calls `backend.time_decode_step(batch=B*(k+1))` —
a plain decode step with an inflated batch — against an engine constructed with no
speculative config at all. **No rejection sampler executes during the measurement.** The
grid varies `k` from 1 to 7, but `k` only enters as a multiplier on `batched_tokens`; every
point is an ordinary forward pass. `REJECTION_SAMPLER_COST_PER_TOKEN_S = 1.6e-07` remains
what it always was: derived from a vocabulary-sized gather at H100 bandwidth, tagged
`DERIVED`, unvalidated.

Two things follow:

- **The stage needs redesigning, not re-running.** Isolating that kernel needs a
  differential measurement — identical `batched_tokens` with and without speculation
  enabled — which means a second engine with a `speculative_config`. Until then the stage
  should not claim to retire the constant.
- **The 11 points are ordinary decode samples wearing the wrong label**, and they are worth
  less than they first appear. Their `batched_tokens` span **16–256**, which is inside the
  decode grid's own 1–256 range: the budget guard cut the stage before it reached the large
  batches its grid defines (`REJECTION_BATCHES × (k+1)` would have run to 2048). So they add
  replication where specsim already has samples, not reach. Folding them in is still free
  and still worth doing — more samples narrow the residual scatter — but it is a small win,
  not the missing leverage.

There is a second-order lesson in that truncation. The value-ordered stage list exists so
that the cheapest and most valuable measurements happen first (D-016), and it worked: fit
and holdout completed. But the stage that got cut was cut *mid-grid*, leaving a partial
sweep whose truncation is invisible in the artifact. A stage that cannot finish its grid
should record where it stopped, so a later reader does not mistake 11 points for the
experiment that was designed.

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

### 1.3 The kv_blocks stage never relaunches the engine, so five of six rows are meaningless

The stage loops over six `(max_num_seqs, max_num_batched_tokens, gpu_memory_utilization)`
configs, computes a distinct prediction for each — 12416, 12272, 11984, 10832, 11408,
12560 — and then reads `backend.num_gpu_blocks` from **the one engine that is already
running**, six times. All six rows record the same observation, 12085. The comment above the
loop says "Cost is the relaunches", acknowledging the relaunch that never happens.

Five of those six rows pair a prediction for config X with an observation from config Y.

**The published +0.84% is nonetheless correct, and that is worth stating precisely.** The
live engine ran at `max_num_seqs=256, max_num_batched_tokens=8192, util=0.90`
(`VllmBackend` defaults). The quoted row is `128/8192/0.90`. Those are different configs
that happen to predict the same 11984 blocks, because the memory model's activation term
scales with the token budget and not with the seat count. So the comparison is sound by
coincidence of which variable matters — **but nothing in the code knows that.** A harness
that cannot demonstrate its own number is right is not much better than one that is wrong.

Two fixes, in order:

1. **Assert, don't hope.** The stage should compare against the live engine's actual config
   and record which row that is. One row, correctly labelled, beats six rows of which five
   are noise. This is free.
2. **Then relaunch.** Six engine starts rather than one turns a single validated point into
   six, across an 8× range of token budget (2048–16384) and a 0.85–0.95 range of
   utilisation. Budget it in minutes per config rather than seconds — the dominant cost is
   loading 16 GB of weights, not the measurement — but it is still the cheapest real
   validation left anywhere in this list.

### 1.4 The fit accepts a point that is physically impossible

The fastest decode sample in the shipped DB is **16.669 ms** at `batched_tokens=1,
kv_tokens=160`. Reading Llama-3.1-8B's 16.06 GB of bf16 weights exactly once, at the L40S's
full 864 GB/s and with no attention, no sampling and no overhead, takes **18.59 ms**.

The measurement is 10% below the floor a decode step cannot go under. It is not a
calibration question — it is not a number.

The likely mechanism is the prefill-cancelling subtraction, `decode_step = (t_T − t_1)/(T−1)`.
An inflated `t_1` — the first generation of the whole sweep, carrying warm-up — shrinks the
numerator and biases the step time *downward*. The two next-fastest points, 21.2 ms and
21.6 ms, sit comfortably above the floor, which is consistent with a first-point effect
rather than a systematic one.

This point is in the **fit** set, not the holdout, so it is currently biasing `c_fixed`.

The durable fix is a gate, not a manual deletion — the same shape as
`back_out_efficiencies` refusing an efficiency above 1.0 (D-019). specsim already knows the
weight bytes and the device bandwidth, so it can compute this floor itself and refuse any
fitted point beneath it. **A measurement faster than physics allows should fail loudly, and
right now it fits quietly.** Add a discard-and-report pass, plus a warm-up generation before
the first timed one.

### 1.5 Smaller things in the same class

- `specsim validate --golden <dir>` accepts the flag, prints "not yet wired", and silently
  uses the bundled set. Wire it or remove it; an option that acknowledges being ignored is
  worse than no option.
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

- **Publish `specsim-vllm` to PyPI.** Version is still `0.1.0.dev0`; the README tells people
  to `pip install` something that is not there yet.
- **The vLLM pin.** Replicating 0.27.1 while upstream is at 0.28.0. CI annotates the gap on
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

1. §1.4 — the physical-plausibility gate. A wrong number in the fit outranks a missing one,
   and this is an afternoon.
2. §1.2 — the joint prefill/decode fit. This is the one with real modelling in it, and it
   decides whether §2 needs to buy compute points at all. §1.1's eleven points come along
   for free once the fit stops keying on `kind` alone.
3. §1.3 — make the kv_blocks stage assert which row is live. Free, and it converts a
   coincidentally-correct headline into a defended one.
4. §2.1 — buy the ~100 held-out points for $2 and retire the calibration row.
5. §5 rows 1–2 — one multi-GPU node retires two uncalibrated constants at once.
6. §3 — an H100, whenever one becomes obtainable. Highest value, lowest controllability.
