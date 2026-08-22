# specsim

**Tell specsim your model, your GPUs, your traffic and your SLO. It tells you the exact
`vllm serve` flags to run — including whether speculative decoding helps, at what draft
length, and above what concurrency to turn it down.**

> ### Status: validated, not yet public
> The accuracy claims below are live and CI-enforced — see
> [`VALIDATION.md`](VALIDATION.md). What is *not* here: any number measured on our own
> hardware. specsim was built without a GPU, and its `SELF_MEASURED` provenance tier is
> empty by construction. Read
> ["where specsim is wrong"](VALIDATION.md#where-specsim-is-wrong) before trusting a
> recommendation.

Real output, not a mock-up:

```console
$ specsim advise --model meta-llama/Llama-3.1-8B-Instruct --gpus 1 --device h100_sxm \
                 --trace gsm8k --qps 20 --ttft 300 --tpot 25 \
                 --current-flags "--max-num-seqs 512"
```

```
Top config (TPOT p90 = 4.0 ± 0.4 ms, $0.25/M tok, 100% SLO goodput)   [INTERPOLATED · THIRD_PARTY]
  tp=1  max_num_seqs=64  max_num_batched_tokens=512  kv=fp8
  speculative: eagle3, k=2   (alpha = [0.72 0.67], domain=gsm8k, src: specdecode-bench)
  → E[tokens] = 2.20 ± 0.00 per round; the constant-alpha assumption would be +1.4% off

  Draft length collapses under load — paste the table, don't pick one k:
    "num_speculative_tokens_per_batch_size": [[1,15,4],[16,63,3],[64,64,2]]

  ⚠ this table is ignored when --data-parallel-size > 1 (vLLM falls back to the static
    num_speculative_tokens)
  ⚠ crossover: speculation still pays at every concurrency examined, but the best draft
    length drops to 1 at B=256 — lower k rather than switching off

Run this:
  vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 1 \
    --max-num-seqs 64 --max-num-batched-tokens 512 --gpu-memory-utilization 0.9 \
    --kv-cache-dtype fp8 \
    --speculative-config '{"method":"eagle3","num_speculative_tokens":2,
                           "num_speculative_tokens_per_batch_size":[[1,15,4],[16,63,3],[64,64,2]]}'

(144 candidates -> 144 survive pruning; searched in 0.92s)

Diff vs your current flags:
  max-num-seqs 512 -> 64
  +kv-cache-dtype fp8
  +speculative-config ...
```

Note what that last warning does *not* say. specsim will not tell you to switch
speculation off here, because [published measurement](https://arxiv.org/abs/2601.11580)
shows EAGLE staying net-positive through batch 128 on H100. What it says instead is that
the right `k` falls from 4 to 2 across the concurrency range — a schedule, not a setting.

## Why this exists

vLLM already ships [Dynamic Speculative
Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/):
`num_speculative_tokens_per_batch_size` takes a `[start_bs, end_bs, optimal_K]` table and
`K=0` disables speculation for a range. The mechanism is done.

**What's missing is any method for choosing the numbers.** vLLM's own documentation gives
an example table and no methodology — no benchmarking guide, no tuning procedure, nothing
that tells you whether *your* model on *your* GPUs at *your* traffic should drop to `k=1`
at concurrency 64 or 256. Getting it wrong in either direction costs real money: too
aggressive and you burn verify FLOPs at high load, too conservative and you leave 1.5x on
the floor at low load.

specsim computes that table. That is the product; the simulator underneath is machinery.

## What specsim does *not* claim

Per-position acceptance decay and load-dependent optimal `k` are **not our findings** —
they are established results, and specsim implements rather than discovers them:

- [**SpecDecode-Bench**](https://arxiv.org/abs/2601.11580) — *"Speculative Decoding:
  Performance or Illusion?"* (Liu, Yu, Park, Stoica, Cheung). The first systematic study of
  SD on production vLLM. Already reports that "acceptance length varies markedly across
  output token positions, requests, and datasets" and that "verification by the target
  model dominates the execution."
- [**SDSL**](https://arxiv.org/pdf/2603.11053) — throughput-optimal SD hyperparameters,
  analytically.
- [**Nightjar**](https://arxiv.org/pdf/2512.22420),
  [**DSDE**](https://arxiv.org/pdf/2509.01083) — dynamic SD, including disabling under load
  and offloading the draft model to reclaim KV cache.

specsim's contribution is narrower and more boring: **closing the loop from those results
to a flag you can paste**, with calibrated uncertainty on every number.

## Honest provenance: nothing here was measured by us

specsim v0.1 was built without access to a GPU. It contains **no self-measured kernel
timings at all.** Every cost estimate is tagged on two axes:

| | |
|---|---|
| **Fidelity** | `MEASURED` · `INTERPOLATED` · `EXTRAPOLATED` · `ANALYTIC` — *how* it was derived |
| **Provenance** | `SELF_MEASURED` · `THIRD_PARTY` · `VENDOR_SPEC` · `DERIVED` — *whose* measurement backs it |

In v0.1 the `SELF_MEASURED` tier is **empty**. Fidelity alone would be misleading: an
`INTERPOLATED` estimate fitted to someone else's published H100 numbers is a weaker claim
than one fitted to our own profiling run, and specsim will not let those print identically.
Every `THIRD_PARTY` number carries a citation key resolving to
[`CITATIONS.md`](CITATIONS.md).

**Refusal is the default.** Only H100 SXM has a literature-backed operator table. Ask for
any other device and specsim refuses rather than guessing:

```console
$ specsim advise --device a100_80g_sxm ...
REFUSED: no profile DB for 'a100_80g_sxm'. specsim will not extrapolate kernel times
         across hardware. Re-run with --allow-analytic to get a roofline bound instead,
         stamped LOW CONFIDENCE on every line.
```

## What's actually been checked

Full detail and caveats in [`VALIDATION.md`](VALIDATION.md); the short version:

| Check | Result |
|---|---|
| Accepted length vs ~900K measured verification rounds (4 workloads × 2 proposers) | **exact** — the model is algebraically the same quantity, tolerance 1e-9 |
| EAGLE speedup, Llama-3.1-8B, B=128, gsm8k (published 1.21x) | **1.260 ± 0.132** → +4.1%, published value inside our interval |
| EAGLE speedup, Llama-3-70B, B=1, tp=4 (published up to 1.96x) | **2.039 ± 0.308** → +4.0%, inside interval |
| KV-cache formulas vs vLLM v0.27.1 source, incl. MLA and fp8 scales | **match** |
| Architecture parsing vs published parameter counts (5 models) | **within 0.1%** |
| Published qualitative findings encoded as CI-enforced properties | **4/4 hold** |

Explicitly **not** claimed: top-1 ranking within 5% of measured best, Spearman ρ on config
ranking, step-time MAPE, crossover-QPS error, or CI-calibration coverage. Each needs
measurements on our own hardware that do not exist, so each is listed as not-claimed
rather than quietly dropped.

### One finding worth the repo existing

The V1 design assumed that modelling acceptance as a single scalar `α` "systematically
**over**estimates" expected tokens. Measured across all eight (workload, proposer) pairs
that is false, and for n-gram it is backwards:

| Proposer | Signed error of the constant-α model |
|---|---|
| EAGLE | −6.1% … +14.0% (both signs, small) |
| n-gram | **−18.7% … −70.5%** (always a large *under*estimate) |

n-gram acceptance is bimodal. α₁ is low because the suffix match usually fails outright
(0.157 on gsm8k), but *conditional* on the first token landing, later positions accept at
0.6–0.96 — a hit means a genuine copy run out of the context. A constant-α model anchored
at α₁ therefore understates n-gram badly.

The practical cost of believing the original assumption: you turn n-gram **off when it
should be on**, and you are most wrong on code editing, where measured accepted length is
**9.65 tokens per round**.

## Comparison

| | specsim | [Vidur](https://arxiv.org/abs/2405.05465) (MLSys'24) | [AIConfigurator](https://arxiv.org/pdf/2601.06288) (NVIDIA) | [SpecDecode-Bench](https://arxiv.org/abs/2601.11580) |
|---|---|---|---|---|
| Accuracy | +4.1% on published speedup anchors ([details](VALIDATION.md)) | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
| Spec decode | first-class, per-position α | not a focus | supported | the entire subject |
| Emits runnable flags | ✅ incl. dynamic-SD table | config, not command | ✅ | ❌ |
| Calibrated intervals | ✅ every number | point estimates | point estimates | measured spread |
| Self-measured data | ❌ **none** | ✅ | ✅ vendor tables | ✅ |

**Where they beat specsim** — this matters more than where we win:

- **Vidur** is peer-reviewed, operates at far larger scale, uses trained random-forest
  operator models rather than our interpolation, and has a mature config search. It finds
  the best Llama2-70B config in ~1 h on a CPU against 42K GPU-hours (~$218K) of deployment
  search.
- **AIConfigurator** is vendor-maintained with real measured tables across many devices,
  spans multiple serving frameworks, models disaggregated prefill/decode (specsim does
  not), and has production case studies showing 2x throughput.
- **SpecDecode-Bench** *measured* what specsim only predicts, on production vLLM, and its
  authors include vLLM's co-creator. Their acceptance traces are part of how we validate.

If you have the GPUs to run AIConfigurator against your own hardware, do that instead.
specsim is for the case where you don't, and want an answer with an honest error bar.

## Non-goals

Deliberately out of scope for V1, and not accidental gaps:

- Multi-node deployment, pipeline parallelism, expert parallelism
- Training simulation of any kind
- Cross-datacenter / WAN modelling
- Model *quality* or accuracy effects of quantization — this is a performance tool only
- MoE expert-load-imbalance modelling (V1 assumes uniform routing and says so in output)
- Packet-level network simulation
- Backends other than vLLM (extensible by design; only vLLM implemented)

## Install

```bash
pip install specsim-vllm     # imports as `specsim`; the name `specsim` was taken on PyPI
```

## Contributing a profile DB

If you *do* have a GPU, the highest-value contribution is a profile DB for hardware we
have no data for:

```bash
specsim profile --device h200_sxm --model meta-llama/Llama-3.1-8B-Instruct --out h200.db
specsim validate --db h200.db          # completeness + metadata check
gh pr create --title "profile: h200_sxm"
```

CI checks `meta` completeness on every contributed DB.

## License

Apache-2.0. See [CITATIONS.md](CITATIONS.md) for the provenance of every third-party
number, and note that we deliberately **do not vendor** SpecDecode-Bench's acceptance
traces — that repository carries no license, so `specsim validate` fetches them at run
time instead. See [DECISIONS.md](DECISIONS.md) D-004.
