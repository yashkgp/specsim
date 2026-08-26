# specsim

[![ci](https://github.com/yashkgp/specsim/actions/workflows/ci.yml/badge.svg)](https://github.com/yashkgp/specsim/actions/workflows/ci.yml)
[![python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)](pyproject.toml)
[![license](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)
[![replicates vLLM](https://img.shields.io/badge/replicates%20vLLM-0.27.1-orange)](DECISIONS.md)

**Tell specsim your model, your GPUs, your traffic and your SLO. It tells you the exact
`vllm serve` flags to run — including whether speculative decoding helps, at what draft
length, and above what concurrency to turn it down.**

Every number it prints carries a 90% interval and two tags saying how it was derived and
whose measurement backs it. On hardware it has no calibration for, it refuses instead of
guessing.

Real output, pasted from the binary — run the command yourself and diff it:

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

Run this:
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
| Held-out step-time error | **2.00% MAPE** (n=9, worst 5.67%), across a 25× range of batch and an 800× range of KV |
| Held-out interval coverage | 9/9 inside the nominal 90% prediction interval |
| vLLM's own available KV blocks | 12,085 observed vs **11,984 predicted — +0.84%** |

That is the strongest single result here, and it is about specsim's *model* rather than
its constants: a three-parameter linear model in `(1, kv_tokens, batched_tokens)` is
apparently the right shape for a decode step.

**The constants, meanwhile, do not transfer — and not uniformly:**

| Efficiency factor | H100 (third-party) | L40S (self-measured) |
|---|---|---|
| `HBM_KV_READ_EFFICIENCY` | 0.996 | **0.764** |
| `HBM_WEIGHT_READ_EFFICIENCY` | 0.815 | **0.920** |

They move in *opposite directions*. No single "an L40S is x% of an H100" correction could
ever be right, which is exactly why specsim refuses uncalibrated hardware rather than
scaling a number it already has.

**It is an L40S, not an H100.** No `p5.4xlarge` was obtainable in any of 19 availability
zones across six regions over two days — every one returned `InsufficientInstanceCapacity`,
spot placement scores were 1/10 everywhere, and Capacity Blocks were unavailable. So the
device that got measured is not the device specsim's shipped constants describe, and
nothing above validates those constants. Full write-up, including the two findings that
arrived as arithmetic that could not be true rather than as error messages, in
[`VALIDATION.md`](VALIDATION.md#self-measured-l40s-llama-31-8b-vllm-0271) and `DECISIONS.md`
D-014 through D-019.

## Honest provenance

Every cost estimate is tagged on two axes, and nothing user-facing prints without both:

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

**Refusal is the default.** Only H100 SXM has a calibrated operator model. Ask for any
other device and specsim declines rather than guessing:

```console
$ specsim advise --device a100_80g_sxm ...
REFUSED: no calibrated operator model for 'a100_80g_sxm'. specsim will not extrapolate
         kernel times across hardware -- only 'h100_sxm' has efficiency factors calibrated
         against published measurement. Re-run with --allow-analytic to get a datasheet
         roofline bound instead, stamped LOW CONFIDENCE on every line.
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

specsim's contribution is narrower and more boring: **closing the loop from those results
to a flag you can paste**, with calibrated uncertainty on every number.

## Comparison

| | specsim | [Vidur](https://arxiv.org/abs/2405.05465) (MLSys'24) | [AIConfigurator](https://arxiv.org/pdf/2601.06288) (NVIDIA) | [SpecDecode-Bench](https://arxiv.org/abs/2601.11580) |
|---|---|---|---|---|
| Accuracy | +4.1% on published anchors; 2.0% held-out step time ([details](VALIDATION.md)) | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
| Spec decode | first-class, per-position α | not a focus | supported | the entire subject |
| Emits runnable flags | ✅ incl. dynamic-SD table | config, not command | ✅ | ❌ |
| Calibrated intervals | ✅ every number | point estimates | point estimates | measured spread |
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

## Install

```bash
pip install specsim-vllm     # imports as `specsim`; the name `specsim` was taken on PyPI
specsim info                 # what it knows, and how much of it was measured
```

No CUDA, no GPU, no HF token needed — the whole tool and its test suite run on a laptop.

## Reproduce the validation

The validation suite asserts against third-party traces that are fetched at run time and
[never vendored](DECISIONS.md) (D-004: that repository carries no license), so it lives in
the repo rather than the wheel:

```bash
git clone https://github.com/yashkgp/specsim && cd specsim
uv pip install -e ".[dev]"
uv run pytest tests/validation -v
```

CI runs it on every push, and a failure there is an accuracy regression, not a flake.

## Contributing a profile DB

If you *do* have a GPU, the highest-value contribution is a profile DB for hardware with no
data — an actual H100 above all. `scripts/aws/` contains the harness that produced the L40S
sweep: it launches an instance with no inbound access, runs the sweep against a budget
guard, uploads to S3 and self-terminates, and `teardown.sh` deletes every resource it
recorded creating. **Read it before running it — it creates billable resources.**

```bash
python -m specsim.profile --device h200_sxm --model meta-llama/Llama-3.1-8B-Instruct \
                          --db h200.db --budget-usd 5 --hourly-usd 3.5
python -m specsim.profile --fake ...     # dry-run the whole pipeline with no GPU
```

## Design record

[`DECISIONS.md`](DECISIONS.md) records every non-obvious choice and every place the original
V1 spec turned out to be wrong, with the evidence that changed it — including the four
defects the GPU run exposed and the three launches that failed before it.

[`IMPROVEMENTS.md`](IMPROVEMENTS.md) is the other half of that record: what is still wrong,
what it would cost to fix, and which claims currently rest on the least evidence. It opens
with four defects that need no GPU and no spend, including one number in this README that is
correct for a reason the code cannot yet demonstrate.

**The vLLM pin is a decision, not neglect.** specsim replicates the scheduler behaviour and
CLI surface of exactly one version. That is 0.27.1 while upstream is at 0.28.0, because
moving it means re-reading `vllm/v1/core/sched/scheduler.py` and regenerating the
flag-schema snapshot that emitted flags are checked against — work that has to be done
deliberately or not at all. CI re-checks upstream on every push and annotates the run when
the gap opens, so it cannot quietly become an oversight (D-008).

## License

Apache-2.0. See [`CITATIONS.md`](CITATIONS.md) for the provenance of every third-party
number.
