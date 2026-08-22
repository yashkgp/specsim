# Validation

**specsim v0.1 contains no self-measured data.** It was built without access to a GPU, and
by explicit choice without renting one. Everything below is a comparison against
third-party published measurement, and the `SELF_MEASURED` provenance tier is empty by
construction (DECISIONS.md D-006).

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
0 of 11 outside would happen about 31% of the time. **The spec's 0.85–0.95 coverage target
is not meaningfully testable at this sample size, and specsim does not claim to have met
it.** Measuring it properly needs a sweep we have no hardware for.

---

## Not claimed

The spec's own targets that v0.1 cannot honestly report:

| Spec target | Status |
|---|---|
| Top-1 ranking within 5% of measured best (P0) | **Not claimed.** We have no measured best config of our own to compare against. |
| Spearman ρ ≥ 0.90 on config ranking (P0) | **Not claimed.** Same reason — there is no measured ranking to correlate with. |
| Step-time MAPE ≤ 10% decode / ≤ 8% prefill (P1) | **Not claimed.** No self-measured step times exist. The published coefficients we compare against are a fit, not a per-point measurement, and we calibrated to them. |
| Crossover-QPS error ≤ 20% (P0) | **Not claimed.** No published crossover measurement exists to compare against — SpecDecode-Bench find no net-negative crossover in their range at all. |
| CI calibration 0.85–0.95 (P1) | **Not claimed** at this sample size. See above. |

---

## Where specsim is wrong

Concretely, worst first.

1. **Nothing was measured by us.** Every coefficient traces to a datasheet or someone
   else's published fit. The most likely failure mode is not a wrong formula but a right
   formula calibrated on a workload unlike yours.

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

11. **Every non-H100 device is datasheet-only.** No operator table, no calibration.
    `advise` refuses on them by default; with `--allow-analytic` you get a roofline bound
    stamped `LOW CONFIDENCE`, which is a bound and not a prediction.

---

## Comparison

| | specsim | Vidur (MLSys'24) | AIConfigurator (NVIDIA) | SpecDecode-Bench |
|---|---|---|---|---|
| Accuracy | see above | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
| Spec decode | first-class, per-position α | not a focus | supported | the entire subject |
| Emits runnable flags | ✅ incl. dynamic-SD table | config, not command | ✅ | ❌ |
| Calibrated intervals | ✅ every number | point estimates | point estimates | measured spread |
| Self-measured data | ❌ **none** | ✅ | ✅ vendor tables | ✅ |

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
