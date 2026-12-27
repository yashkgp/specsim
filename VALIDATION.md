# Validation

**specsim contains one self-measured device, and it is not the H100.** It was built
without a GPU (D-006); a $20 budget later bought a single L40S for about forty minutes of
metered time. No `p5.4xlarge` was obtainable in any of 19 availability zones across six
regions (D-014), so the device that got measured is not the device specsim's
literature-calibrated constants came from.

Everything about the **H100** below is still a comparison against third-party published
measurement. The **L40S** rows are `Provenance.SELF_MEASURED`, from
`src/specsim/validate/self_measured/l40s-llama31-8b-20260826.sqlite`. The two are reported separately
throughout, because a single "self-measured" banner over both is exactly the claim the
provenance axis exists to prevent.

That shapes what can honestly be claimed, so this document is organised around the
distinction:

| | |
|---|---|
| **Validation** | specsim predicts a number it was not fitted to, and the number is checked against a published measurement. |
| **Regression guard** | specsim reproduces something it *was* fitted to. Catches a broken derivation. Proves nothing about accuracy. |
| **Not claimed** | The spec asks for it and we cannot produce it. Listed, not hidden. |

Reproduce all of it with:

```bash
specsim validate
```

Third-party traces are fetched at run time and never vendored (DECISIONS.md D-004), so
these tests skip cleanly offline.

---

## What is validated

### The acceptance model is exact, not approximate

Checked against SpecDecode-Bench's per-round accepted-length traces for Llama-3.1-8B on
H100 — roughly **900,000 verification rounds** across four workloads and two proposers.

`expected_tokens(k)` telescopes to the empirical mean of `acc_len` once `k` covers the
longest observed run (see `validate/traces.py` for the derivation), so this is an algebraic
identity rather than a fit. Tolerance is `1e-9`, not a percentage.

| Workload | Proposer | Rounds | Measured | specsim | Error |
|---|---|---|---|---|---|
| gsm8k | EAGLE | 49,612 | 3.069721 | 3.069721 | 0 |
| gsm8k | n-gram | 49,848 | 1.458874 | 1.458874 | 0 |
| sharegpt | EAGLE | 229,457 | 3.332147 | 3.332147 | 0 |
| sharegpt | n-gram | 225,541 | 4.334486 | 4.334486 | 0 |
| cnn | EAGLE | 96,644 | 3.162410 | 3.162410 | 0 |
| cnn | n-gram | 96,856 | 2.632842 | 2.632842 | 0 |
| instructcoder | EAGLE | 125,164 | 3.765364 | 3.765364 | 0 |
| instructcoder | n-gram | 130,989 | 9.651789 | 9.651789 | 0 |

Also exact against EAGLE-3's independently published cumulative rates: `.75/.55/.41` gives
`E[tokens](3) = 2.71`.

### Speedup, out of sample

These are the real accuracy checks — published measured speedups specsim was never fitted
to.

| Case | Published | specsim | Error | Inside 90% CI |
|---|---|---|---|---|
| EAGLE, Llama-3.1-8B, B=128, gsm8k, tp=1 | 1.21x | 1.260 ± 0.132 | **+4.1%** | ✅ |
| EAGLE, Llama-3-70B, B=1, tp=4, k=2 | up to 1.96x | 2.039 ± 0.308 | **+4.0%** | ✅ |

Caveat on the second: "up to 1.96x" is a maximum over the configurations *they* swept, so
it is a lower bound on their best case. A specsim prediction above it is not necessarily
contradicted, which is why only `k=2` is asserted. At `k=3` specsim predicts 2.28x and at
`k=4` 2.43x; those are recorded, not treated as passes.

### Published qualitative findings, encoded as properties

Each of these is a test, not a paragraph.

| Finding | Source | Holds |
|---|---|---|
| "Verification by the target model dominates the execution" | SpecDecode-Bench | ✅ 64% of round time at B=1, rising to 91% at B=512 |
| Speedup shrinks monotonically as batch grows | SpecDecode-Bench | ✅ 2.06x → 1.08x over B=1…512 |
| EAGLE stays net-positive through B=128 on H100 | SpecDecode-Bench | ✅ no net-negative crossover claimed in range |
| Optimal `k` falls with concurrency | SDSL, Nightjar, DSDE | ✅ 4 → 3 → 2 → 1 |

### The memory model, against vLLM's source

Closed-form arithmetic, so it is checked against the authority rather than a measurement —
`vllm/v1/kv_cache_interface.py` at the pinned v0.27.1. Three things came out of reading it
that a from-first-principles formula would have got wrong:

- **MLA has no factor of two and `num_kv_heads=1`**, hardcoded at
  `mla_attention.py:1146`, with width `kv_lora_rank + qk_rope_head_dim = 576` per vLLM's own
  comment. So **MLA KV cache is replicated across TP ranks** — tensor parallelism buys
  DeepSeek-family models weight headroom and *no* KV headroom. A Llama-shaped formula would
  have overstated DeepSeek-V3's KV cache by **~85x**, rejecting every workable config in
  the memory prune.
- **fp8 KV is not half of bf16 KV.** `unpadded_page_size_bytes` carves per-token-head fp32
  scales from the same allocation, making the real ratio **0.516**.
- `FullAttentionSpec` uses `head_size + head_size_v`, so asymmetric K/V widths are
  representable.

Architecture parsing is checked against published parameter counts, all within **0.1%**:

| Model | Published | specsim |
|---|---|---|
| Llama-3.1-8B | 8.03B | 8.03B |
| Llama-3.3-70B | 70.6B | 70.55B |
| Qwen3-32B | 32.8B | 32.76B |
| Mixtral-8x7B | 46.7B | 46.70B |
| DeepSeek-V3 | 671B | 671.03B |

---

## Findings

Three results worth stating on their own, because each contradicts something the V1 spec
asserts.

### V-001 — the constant-alpha assumption does not systematically overestimate. For n-gram it badly *under*estimates.

The spec states that modelling acceptance as a single scalar `α` "systematically
**over**estimates expected tokens, with error compounding in `k`." Measured across all
eight (workload, proposer) pairs:

| Workload | Proposer | α₁ | Signed error of the constant-α model |
|---|---|---|---|
| gsm8k | EAGLE | 0.716 | **+14.0%** |
| cnn | EAGLE | 0.693 | +2.9% |
| sharegpt | EAGLE | 0.694 | −2.1% |
| instructcoder | EAGLE | 0.717 | −6.1% |
| gsm8k | n-gram | 0.157 | **−18.7%** |
| cnn | n-gram | 0.299 | −45.8% |
| sharegpt | n-gram | 0.348 | −64.6% |
| instructcoder | n-gram | 0.649 | **−70.5%** |

For EAGLE the error is small and takes both signs. For n-gram it is large and negative
everywhere.

**Mechanism.** n-gram acceptance is bimodal. α₁ is low because the suffix match usually
fails outright, but *conditional* on the first token landing, later positions accept at
0.6–0.96 — an n-gram hit means a genuine copy run out of the context. A constant-α model
anchored at α₁ therefore understates n-gram badly.

EAGLE-3 makes the same point from the other side: its published cumulative rates decay
steeply (.75 → .41), which invites the decaying-acceptance story, but the *conditional*
alphas are .750/.733/.745 — essentially flat. The constant-α model is within **0.9%** there.

**Why it matters.** A tool that believed the spec would reason "geometric overestimates, so
I am being conservative," and would turn n-gram **off when it should be on**. It would be
most wrong on code editing, where n-gram is strongest — measured accepted length **9.65**.

### V-002 — EAGLE acceptance transfers across domains; n-gram acceptance does not

| Proposer | α₁ range across four workloads | Ratio |
|---|---|---|
| EAGLE | 0.693 – 0.717 | 1.03x |
| n-gram | 0.157 – 0.649 | **4.1x** |

A learned draft head generalises. n-gram acceptance is a property of how repetitive the
*text* is, not of any trained model, so a profile measured on one workload says almost
nothing about another. specsim refuses to transfer an n-gram profile across domains and
warns whenever it reports one.

### V-003 — context length is a first-order input, and getting it wrong cost 32%

The first attempt at the B=128 anchor assumed 2048 tokens of context and predicted 1.60x
against a published 1.21x. Their gsm8k traces average **178** tokens, not 2048. With the
right value the prediction is 1.260x, a +4.1% error.

Short context means a small KV-read term, which means the step is less memory-bound, which
means the compute term dominates at lower concurrency, which means less speedup. This is
not a tuning detail — it changes the answer by a third, and any capacity plan that guesses
at context length inherits that error.

---

## CI calibration

Reported honestly, because a coverage number is easy to overclaim.

Of 11 published points, **11 fall inside specsim's 90% intervals**. That looks perfect and
mostly is not evidence:

- **8 of the 11** are the accepted-length identities above. Those are covered *by
  construction* — the model computes the same algebraic quantity as the measurement. They
  say nothing about interval width.
- That leaves **3 informative points** (EAGLE-3's `E[tokens](3)`, and the two speedup
  anchors), all 3 covered.

Three-for-three is far too little to distinguish correct calibration from intervals that
are simply too wide. For reference, even with perfectly calibrated 90% intervals, seeing
0 of 11 outside would happen about 31% of the time.

The L40S sweep adds **9 held-out step-time points, 9 of 9 covered** — genuinely
informative, since each is a prediction interval for an observation the fit never saw. It
does not rescue the number. Twelve informative points with zero misses is what perfectly
calibrated 90% intervals produce 28% of the time, so the test still cannot separate
"correct" from "too wide", and the two sets are not poolable anyway: one is third-party
speedup on H100, the other self-measured step time on L40S.

**The spec's 0.85–0.95 coverage target is still not meaningfully testable at this sample
size, and specsim does not claim to have met it.** What would settle it is a sweep with
enough held-out points to put a useful interval on the coverage itself — roughly 100, or
about $2 more of L40S time than the run that produced these nine.

---

## Not claimed

The spec's own targets specsim still cannot honestly report:

| Spec target | Status |
|---|---|
| Top-1 ranking within 5% of measured best (P0) | **Not claimed.** We have no measured best config of our own to compare against. |
| Spearman ρ ≥ 0.90 on config ranking (P0) | **Not claimed.** Same reason — there is no measured ranking to correlate with. |
| Step-time MAPE ≤ 10% decode / ≤ 8% prefill (P1) | **Decode: met, on the L40S only** — 2.00% held out (n=9), see above. **Prefill: not claimed** — the 15 prefill points were spent backing out the compute term, none held out. Neither says anything about the H100 numbers specsim ships, which are a published fit we calibrated to rather than a per-point measurement. |
| Crossover-QPS error ≤ 20% (P0) | **Not claimed.** No published crossover measurement exists to compare against — SpecDecode-Bench find no net-negative crossover in their range at all. |
| CI calibration 0.85–0.95 (P1) | **Not claimed** at this sample size. See above. |

---

## Where specsim is wrong

Concretely, worst first.

1. **No coefficient specsim ships was measured by us.** One device has been profiled and
   it is an L40S; every constant in `constants.py` describes an H100 and traces to a
   datasheet or someone else's published fit. The most likely failure mode is therefore
   not a wrong formula but a right formula calibrated on a workload unlike yours — and
   the L40S run is direct evidence that the *formula* is the sturdier half (2.00% held
   out on hardware it was never fitted to) while the *constants* are the fragile one
   (item 12).

2. **The efficiency factors are calibrated at exactly one point** — Llama-3.1-8B, H100,
   instructcoder, tp=1, batch 1–64. Applying them to another model or dtype is
   extrapolation. Applying them to another *device* is refused outright unless you pass
   `--allow-analytic`.

3. **Collectives are uncalibrated.** The spec is explicit that `α + β·n` must be measured
   per `tp_size`, and we have no cluster. The coefficients are plausible published NCCL
   figures carrying ±50%, the widest intervals in specsim. Treat the `tp` axis of any
   recommendation as much softer than the rest. They largely cancel in a speedup *ratio*
   and do not cancel in absolute TPOT.

4. **The compute/collective overlap factor is the spec's own uncalibrated 0.85 default.**
   It is applied uniformly, which is wrong in a known direction: latency-bound small
   collectives overlap far worse than bandwidth-bound large ones, so this understates cost
   at small batch and overstates it at large batch.

5. **The activation term is an unfitted constant.** vLLM measures it with a profiling pass
   at startup; we estimate it from live-tensor counts and carry ±30%. It propagates into
   the KV-block count, so it is visible rather than hidden — but it is the memory model's
   soft spot.

6. **The rejection-sampler coefficient is derived, not measured.** No published number
   isolates that kernel from total step time. It is small at low batch and not small at
   B=256 with k=5, which is precisely where we cannot check it.

7. **Acceptance profiles for a 70B target are measured on 8B.** The 70B anchor transfers an
   8B EAGLE profile. A head trained for a stronger target would plausibly accept less, so
   that prediction is probably optimistic.

8. **MoE routing is assumed uniform.** Real deployments see skew, and the busiest expert —
   not the average — sets step time. Declared a non-goal; warned about in every MoE output.

9. **Prefix-cache hit rate is a user-supplied constant.** The spec asks for it to be
   derived from the trace. specsim takes a flag, so a rate that drifts from reality drifts
   the prediction with it.

10. **Small batch is launch-overhead territory.** `PER_STEP_OVERHEAD_S` comes from a
    published vLLM fit and is an engine property, not a hardware one. It does not transfer
    across vLLM versions, which is why the replicated version is pinned and CI warns on
    drift.

11. **Every device except the L40S is datasheet-only.** No operator table, no
    calibration. `advise` refuses on them by default; with `--allow-analytic` you get a
    roofline bound stamped `LOW CONFIDENCE`, which is a bound and not a prediction. The
    L40S now has measured coefficients — and measuring it showed the datasheet-only path
    is worse than it looked, because the H100 efficiency factors do not transfer (below).

12. **The efficiency factors are per-device, and we now have evidence of how far off they
    travel.** `HBM_KV_READ_EFFICIENCY` is 0.996 on H100 and **0.764** measured on L40S — a
    30% error in the term that dominates long-context decode. `constants.py` always warned
    that applying these to other hardware was extrapolation; this quantifies it for one
    hop. `advise --allow-analytic` on a device with no table is therefore not merely
    uncertain, it is biased in a direction that depends on the device.

13. **`c_compute` fitted on decode-only points is not the tensor-core term.** At decode the
    step is memory-bound and GEMM time hides behind the weight read, so the additive
    roofline's token-linear coefficient is an effective marginal cost. Backing it out as an
    efficiency gave 471 TFLOPS on a 181 TFLOPS card; `back_out_efficiencies` now refuses
    any value above peak. The compute term has to come from prefill, where it is not
    hidden.

---

## Self-measured: L40S, Llama-3.1-8B, vLLM 0.27.1

One device, one model, one engine version, 2026-08-26. `g6e.2xlarge` in us-east-2, driver
595.91.07, clocks locked at 2520 MHz, `TRITON_ATTN`, bf16 weights and bf16 KV, prefix
caching off. 30 fit points, 9 held out. Raw DB in `src/specsim/validate/self_measured/`, which ships inside the installed
package -- `specsim info` lists it, and evidence nobody can open is not evidence.

### Reproduce the fit

Run `specsim replay` from the installed package. The original result below
uses all 30 training measurements. A second fit excludes the training point at
batch 1, KV 160, where the recorded step took 16.669 ms. The screen assumes
one pass over the dense bf16 weights at peak memory bandwidth. It allows for
an input embedding lookup and up to one L2 cache of resident weights.

```text
estimated minimum = (parameter bytes − 2 × vocabulary × hidden size − L2 bytes)
                    / peak memory bandwidth
                  = 17.256 ms on this L40S
```

The second fit uses 29 points and scores **1.61% MAPE** (worst 4.88%) on the
same nine holdouts. Three individual errors increase. This retrospective
comparison needs replication on a fresh sweep. The screen never removes
holdouts or modifies the database. Future real single-GPU runs warm up once
before measuring and report excluded training points. We skip the screen for
synthetic sweeps and mixture-of-experts models.

The original database also has 11 rows marked `verify` from ordinary decode
calls. Neither fit uses them. Its six KV-block rows repeat one observation
from the live configuration `256 / 8192 / 0.90`. Only the 8192-token,
0.90-utilization comparison below applies. The prediction is independent of
sequence count here. New runs record the live configuration once.

### Does the roofline decomposition hold on a device it was never calibrated on?

| Check | Result | Target |
|---|---|---|
| Held-out step-time MAPE | **2.00%** (n=9, worst 5.67% at b=48, kv=13824) | ≤ 10% |
| Held-out interval coverage | 9/9 | 0.85–0.95 nominal 90% |
| In-sample MAPE / R² | 3.38% / 0.9645 | — |
| vLLM available KV blocks | **12,085 observed vs 11,984 predicted, +0.84%** | ≤ 2% |

The three-parameter linear model in `(1, kv_tokens, batched_tokens)` was
fitted on 30 points. Held-out batch sizes range from 3 to 192 and KV token
counts from 864 to 55,296. Nine points are insufficient to calibrate interval
coverage.

The KV-block row is the memory model checked against vLLM's own startup number, on
hardware it has never seen, with the activation term that carries a deliberate ±30%
band (D-018). It does not validate the activation constant alone — the block count nets
weights, activations and non-torch overhead together, so compensating errors would look
identical.

### Measured coefficients

| | measured | 90% interval |
|---|---|---|
| `c_fixed` | 2.1423e-02 s | [2.090e-02, 2.194e-02] |
| `c_kv` | 1.9851e-07 s/token | [1.787e-07, 2.183e-07] |
| `c_compute` | 3.4122e-05 s/token | [2.289e-05, 4.536e-05] |

`c_compute` is quoted for completeness and **must not be read as a tensor-core efficiency**
— see "where specsim is wrong" item 13. Its interval spans a factor of two, which is the
fit honestly reporting that decode points give it very little leverage.

### Do the H100 efficiency factors transfer? Mostly not.

| Factor | H100 (third-party) | L40S (self-measured) | |
|---|---|---|---|
| `HBM_KV_READ_EFFICIENCY` | 0.996 | **0.764** | 30% lower |
| `HBM_WEIGHT_READ_EFFICIENCY` | 0.815 | **0.920** | 13% higher |
| `TENSOR_CORE_EFFICIENCY` | 0.773 | ~0.95 (from prefill) | see below |

This is the most useful thing the run produced, and it goes the opposite way for the two
memory terms. KV reads on the L40S reach 76% of GDDR6 bandwidth where H100's HBM3 reaches
essentially all of it; weight streaming does *better* on the L40S than on the H100. A
uniform "L40S is x% of an H100" correction would be wrong in both directions at once.

`TENSOR_CORE_EFFICIENCY` comes from prefill, where compute is not hidden behind the weight
read. Marginal cost per token across consecutive chunk sizes gives 150–210 TFLOPS, against
a dense bf16 peak of 181. The spread is real — a single timing per point, and prefill
attention is quadratic within a chunk — so this is quoted loosely on purpose.

### A device-spec bug the measurement caught

`l40s.yaml` carried `bf16: 362.05e12`, which is NVIDIA's **with-sparsity** headline. Every
other device file uses dense; `h100_sxm.yaml` even carries a comment saying so. Corrected
to 181.05e12, confirmed three ways: 142 SMs × 512 FLOP/clk × 2.52 GHz = 183 TFLOPS from
first principles; NVIDIA's own dense figure of 181.05; and the measured 150–210 TFLOPS,
which is ~100% of dense and an implausible ~50% of sparse (D-019).

Every roofline bound specsim produced for the L40S was 2x optimistic on the compute term
before this run.

---

## Comparison

| | specsim | Vidur (MLSys'24) | AIConfigurator (NVIDIA) | SpecDecode-Bench |
|---|---|---|---|---|
| Accuracy | see above | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
| Spec decode | first-class, per-position α | not a focus | supported | the entire subject |
| Emits runnable flags | ✅ incl. dynamic-SD table | config, not command | ✅ | ❌ |
| Calibrated intervals | ✅ every number | point estimates | point estimates | measured spread |
| Self-measured data | 1 device (L40S); H100 is third-party | ✅ | ✅ vendor tables | ✅ |

**Where they are better.** Vidur is peer-reviewed, operates at far greater scale, uses
trained random-forest operator models rather than our interpolation, and has a mature
config search — it finds the best Llama2-70B config in about an hour of CPU against ~42K
GPU-hours (~$218K) of deployment search. AIConfigurator is vendor-maintained with real
measured tables across many devices, spans multiple serving frameworks, models
disaggregated prefill/decode (specsim does not), and has production case studies showing 2x
throughput. SpecDecode-Bench *measured* what specsim only predicts, on production vLLM, and
its authors include vLLM's co-creator — their traces are how we validate.

If you have the GPUs to run AIConfigurator against your own hardware, do that instead.
specsim is for the case where you don't, and want an answer with an honest error bar.

---

## Kill criterion

Decided in advance (DECISIONS.md D-011): if specsim could not reproduce SpecDecode-Bench's
speedup curve within 15%, all accuracy claims would be dropped and the repo reframed as an
analysis and flag-generation tool.

**Status: passed.** Both anchors land within 4.1%, with the published values inside our
intervals. The accuracy claims in this document stand — bounded strictly by the "not
claimed" section above.
