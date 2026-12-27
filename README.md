# specsim

[![ci](https://github.com/yashkgp/specsim/actions/workflows/ci.yml/badge.svg)](https://github.com/yashkgp/specsim/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![replicates vLLM](https://img.shields.io/badge/replicates%20vLLM-0.27.1-orange)](DECISIONS.md)

**Choose a speculative decoding schedule for vLLM before renting a GPU.**
Given your model, hardware, traffic and latency targets, specsim estimates how
many tokens to draft at each batch size and prints proposed `vllm serve` flags.

H100 SXM estimates use published measurements. The bundled **L40S**
experiment checks a separate decode step model. Both are useful for planning.
Benchmark the proposed flags with your weights and workload before deployment.

## Reproduce the experiment offline

Use Python 3.11 or 3.12. From a checkout, install the project in a virtual
environment. The replay itself needs no network, CUDA, model weights or token.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
specsim replay
```

| Fit on Llama 3.1 8B, L40S | Training points | Held-out points | Mean absolute percentage error |
|---|---:|---:|---:|
| Original | 30 | 9 | **2.00%** |
| Screened for a low timing | 29 | 9 | **1.61%** |

![Signed decode step error for both fits. The largest miss occurs at batch 48 and 13,824 KV tokens.](docs/l40s-holdout.png)

The screened fit removes a single 16.669 ms training measurement below the
estimated time to read the weights. Error falls on six of nine held-out cases
and rises on three. This is a sensitivity check on one experiment. It says
nothing about end-to-end latency or which serving configuration wins.
[Review the assumptions and original data](VALIDATION.md#self-measured-l40s-llama-31-8b-vllm-0271).

## Plan a serving configuration

Run `specsim info` to list models and devices. The example below fetches
a public SpecDecode-Bench trace on first use and caches it in
`~/.specsim/cache`. The timings and cost in the output are estimates.
Flag names are checked against a snapshot of vLLM 0.27.1. The simulator does
not start a server or select a compatible draft checkpoint for you.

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

  ⚠ this table is ignored when --data-parallel-size > 1 (vLLM falls back to the static num_speculative_tokens)
  ⚠ crossover: speculation still pays at every concurrency examined, but the best draft length drops to 1 at B=256 -- lower k rather than switching off

Suggested vLLM flags (verify model compatibility before serving):
  vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 1 \
    --max-num-seqs 64 --max-num-batched-tokens 512 --gpu-memory-utilization 0.9 \
    --kv-cache-dtype fp8 \
    --speculative-config '{"method":"eagle3","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,15,4],[16,63,3],[64,64,2]]}'

(144 candidates -> 0 rejected on memory, 0 on an analytic SLO bound, 144 survive (100.0%); searched in 0.91s)

Diff vs your current flags:
  +tensor-parallel-size 1
  max-num-seqs 512 -> 64
  +max-num-batched-tokens 512
  +gpu-memory-utilization 0.9
  +kv-cache-dtype fp8
  +speculative-config {"method":"eagle3","num_speculative_tokens":2,"num_speculative_tokens_per_batch_size":[[1,15,4],[16,63,3],[64,64,2]]}
```

For this workload, [published measurement](https://arxiv.org/abs/2601.11580)
shows EAGLE staying net-positive through batch 128 on H100. The recommended
`k` falls from 4 to 2 as concurrency approaches 64.

## Why this exists

vLLM already ships [Dynamic Speculative
Decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/):
`num_speculative_tokens_per_batch_size` takes a `[start_bs, end_bs, optimal_K]` table and
`K=0` disables speculation for a range. The mechanism is done.

The practical question is how to choose those ranges. A longer draft can be
useful at low concurrency and waste verification work at high concurrency.
Use `curve` to inspect the modeled tradeoff at each batch size.

```console
$ specsim curve --model meta-llama/Llama-3.1-8B-Instruct --device h100_sxm --trace gsm8k
```

```
meta-llama/Llama-3.1-8B-Instruct on h100_sxm tp=1, eagle3 acceptance measured on 'gsm8k', avg_kv_len=177
  batch  best k            speedup  verify share
      1       4      2.060 ± 0.277           64%
      2       4      2.042 ± 0.273           64%
      4       4      2.007 ± 0.264           65%
      8       4      1.941 ± 0.249           66%
     16       3      1.840 ± 0.230           71%
     32       3      1.691 ± 0.199           74%
     64       2      1.505 ± 0.167           80%
    128       2      1.321 ± 0.137           84%
    256       1      1.175 ± 0.119           89%
    512       1      1.081 ± 0.117           91%

num_speculative_tokens_per_batch_size:
  [[1, 15, 4], [16, 63, 3], [64, 255, 2], [256, 256, 1]]
```

`verify share` is the reason the curve decays: as the batch grows, target-model
verification takes over the round and the draft tokens you are paying for stop being free.

## The $3.65 experiment

specsim was built without a GPU. That is a fine way to write a cost model and a terrible
way to know whether it is right, so the model was eventually pointed at real silicon.

The interesting question was not "can we fit a curve" — of course you can fit a curve to
your own measurements. It was: **does the roofline decomposition survive a device it was
never calibrated on?** specsim's constants are H100, from published third-party numbers.
Fit three parameters on 30 timing points from a *different* GPU, then predict nine
operating points the fit never saw.

| | |
|---|---|
| Held-out step-time error | **2.00% MAPE** (n=9, worst 5.67%), batch sizes 3–192 and 864–55,296 KV tokens |
| Held-out interval coverage | 9/9 inside the nominal 90% prediction interval |
| vLLM's own available KV blocks | 12,085 observed vs **11,984 predicted — +0.84%** |

The three-parameter model uses a fixed cost, a cost per KV token and a cost
per batched token. The coefficients fitted on the L40S differ from the H100
values in two directions.

| Efficiency factor | H100 (third-party) | L40S (self-measured) |
|---|---|---|
| `HBM_KV_READ_EFFICIENCY` | 0.996 | **0.764** |
| `HBM_WEIGHT_READ_EFFICIENCY` | 0.815 | **0.920** |

A single multiplier would miss that difference. The L40S experiment leaves the
published H100 constants unverified. The [validation report](VALIDATION.md#reproduce-the-fit)
and [design record](DECISIONS.md) explain the measurement setup, capacity
constraints and remaining sources of error.

## Honest provenance

Cost estimates carry two kinds of metadata.

| | |
|---|---|
| **Fidelity** | `MEASURED` · `INTERPOLATED` · `EXTRAPOLATED` · `ANALYTIC` — *how* it was derived |
| **Provenance** | `SELF_MEASURED` · `THIRD_PARTY` · `VENDOR_SPEC` · `DERIVED` — *whose* measurement backs it |

Fidelity alone would mislead: an `INTERPOLATED` estimate fitted to someone else's published
H100 numbers is a weaker claim than one fitted to our own profiling run, and specsim will
not let those two print identically. Every `THIRD_PARTY` number carries a citation key
resolving to [`CITATIONS.md`](CITATIONS.md).

The `SELF_MEASURED` tier contains **exactly one device, and it is not the H100** whose
operator model ships in `constants.py`. `specsim info` will tell you so, unprompted:

```
Self-measured profile DBs (Provenance.SELF_MEASURED):
  l40s-llama31-8b-20260826.sqlite
    NVIDIA L40S / meta-llama/Llama-3.1-8B-Instruct / vLLM 0.27.1 / clocks locked
    65 step samples, measured 2026-08-26

The h100_sxm operator model is NOT self-measured: it is fitted to
published third-party numbers. No H100 was obtainable (DECISIONS.md D-014).
```

The raw sweep ships inside the package, so you can open the evidence rather than take the
claim: `sqlite3 $(python -c "import specsim.profile.db as d; print(d.bundled_profile_dbs()[0])")`.

**Refusal is the default.** Only H100 SXM has a calibrated operator model.
Both `advise` and `curve` require `--allow-analytic` for other known devices.

```console
$ specsim advise --device a100_80g_sxm ...
REFUSED: no calibrated operator model for 'a100_80g_sxm'. specsim will not extrapolate
         kernel times across hardware -- only 'h100_sxm' has efficiency factors calibrated
         against published measurement. Re-run with --allow-analytic to get a datasheet
         roofline bound instead, stamped LOW CONFIDENCE.
```

That refusal is a tested behaviour, not a docstring — see `tests/integration/test_refusal.py`.

## What's actually been checked

Full detail and caveats in [`VALIDATION.md`](VALIDATION.md); the short version:

| Check | Result |
|---|---|
| Accepted length vs ~900K measured verification rounds (4 workloads × 2 proposers) | **exact** — algebraically the same quantity, tolerance 1e-9 |
| EAGLE speedup, Llama-3.1-8B, B=128, gsm8k (published 1.21x) | **1.260 ± 0.132** → +4.1%, published value inside our interval |
| EAGLE speedup, Llama-3-70B, B=1, tp=4 (published up to 1.96x) | **2.039 ± 0.308** → +4.0%, inside interval |
| Step-time, held out, self-measured L40S | **2.00% MAPE**, 9/9 coverage |
| Available KV blocks vs vLLM's own startup number | **+0.84%** on real hardware |
| KV-cache formulas vs vLLM v0.27.1 source, incl. MLA and fp8 scales | **match** |
| Architecture parsing vs published parameter counts (5 models) | **within 0.1%** |
| Published qualitative findings encoded as CI-enforced properties | **4/4 hold** |

Explicitly **not** claimed: top-1 config ranking within 5% of measured best, Spearman ρ on
config ranking, or end-to-end serving-latency error. Each needs a measured *best config* we
do not have, so each is listed as not-claimed rather than quietly dropped.

## A finding worth the repo existing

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

specsim turns these results into a batch-size schedule with explicit
assumptions and uncertainty estimates.

## Comparison

| | specsim | [Vidur](https://arxiv.org/abs/2405.05465) (MLSys'24) | [AIConfigurator](https://arxiv.org/pdf/2601.06288) (NVIDIA) | [SpecDecode-Bench](https://arxiv.org/abs/2601.11580) |
|---|---|---|---|---|
| Accuracy | +4.1% on published anchors; 2.0% held-out step time ([details](VALIDATION.md)) | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
| Spec decode | first-class, per-position α | not a focus | supported | the entire subject |
| Emits suggested flags | ✅ incl. dynamic-SD table | config, not command | ✅ | ❌ |
| Uncertainty | Model intervals, coverage under study | point estimates | point estimates | measured spread |
| Self-measured data | 1 device (L40S); H100 is third-party | ✅ | ✅ vendor tables | ✅ |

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

## Contribute or validate

See [CONTRIBUTING.md](CONTRIBUTING.md) for local tests, the validation suite
and a GPU-free profiling dry run. The highest-value hardware contribution
is an independent H100 SXM profile. Check the measurement protocol with the
maintainer before spending money. The scripts in `scripts/aws/` create
billable resources.

## Design record

[`DECISIONS.md`](DECISIONS.md) records every non-obvious choice and every place the original
V1 spec turned out to be wrong, with the evidence that changed it — including the four
defects the GPU run exposed and the three launches that failed before it.

[`IMPROVEMENTS.md`](IMPROVEMENTS.md) tracks open experiments, evidence gaps and
the cost of the next measurement.

The scheduler replica and CLI snapshot target **vLLM 0.27.1**. Updating that pin
requires reviewing the scheduler and regenerating the flag schema. CI reports
version drift (D-008).

## License

Apache-2.0. See [`CITATIONS.md`](CITATIONS.md) for the provenance of every third-party
number.
