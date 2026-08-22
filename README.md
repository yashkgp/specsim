# specsim

**Tell specsim your model, your GPUs, your traffic and your SLO. It tells you the exact
`vllm serve` flags to run — including whether speculative decoding helps, at what draft
length, and above what concurrency to turn it down.**

> ### Status: pre-validation
> The numbers in the example below are **format illustrations, not results.** No accuracy
> claim in this README is live until [`VALIDATION.md`](VALIDATION.md) is filled in from a
> passing `specsim validate` run. This banner comes off at v0.1.0 — see
> [`DECISIONS.md`](DECISIONS.md) D-011 for the gate.

```console
$ specsim advise --model meta-llama/Llama-3.1-8B-Instruct --gpus 4 --device h100_sxm \
                 --trace sharegpt --qps 8 --ttft 300 --tpot 15
```

```
Top config (TPOT p90 = 11.2 ± 1.1 ms, $0.42/M tok, 94% SLO goodput)   [INTERPOLATED · THIRD_PARTY]
  tp=4  max_num_seqs=128  max_num_batched_tokens=8192  kv=fp8
  speculative: eagle3, k=3   (alpha = [.75 .55 .41], n=2000/position, src: eagle3-paper)
  → net speedup 1.71x  vs  1.94x under the constant-alpha assumption (naive overshoots 13%)

  Draft length collapses under load — paste this table, don't pick one k:
    "num_speculative_tokens_per_batch_size": [[1,64,3],[65,128,1],[129,512,0]]

  ⚠ this table is ignored when --data-parallel-size > 1 (vLLM falls back to static k)
  ⚠ MoE routing assumed uniform; real expert imbalance will degrade this estimate

Run this:
  vllm serve meta-llama/Llama-3.1-8B-Instruct --tensor-parallel-size 4 \
    --max-num-seqs 128 --max-num-batched-tokens 8192 --kv-cache-dtype fp8 \
    --speculative-config '{"method":"eagle3","num_speculative_tokens":3,
                           "num_speculative_tokens_per_batch_size":[[1,64,3],[65,128,1],[129,512,0]]}'
  Diff vs your current flags:  max-num-seqs 256 → 128,  +kv fp8,  +eagle3 k=3
```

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

## Comparison

| | specsim | [Vidur](https://arxiv.org/abs/2405.05465) (MLSys'24) | [AIConfigurator](https://arxiv.org/pdf/2601.06288) (NVIDIA) | [SpecDecode-Bench](https://arxiv.org/abs/2601.11580) |
|---|---|---|---|---|
| Accuracy | see [VALIDATION.md](VALIDATION.md) | <9% latency error | 6–12% MAPE on TPOT | measured, not predicted |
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
