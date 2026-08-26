# Citations

Every `THIRD_PARTY` number in specsim carries one or more source keys. This file resolves
them. If a number has no key here, it may not be printed as a prediction.

specsim's `SELF_MEASURED` tier holds exactly one device — an L40S sweep, shipped in
`src/specsim/validate/self_measured/`. **Nothing in this file comes from it.** Every
constant below is still a datasheet figure or someone else's published measurement,
because the device that got measured is not the H100 they describe: no H100 was
obtainable to rent (see [DECISIONS.md](DECISIONS.md) D-014). Where the L40S run *did*
change something, it is a correction rather than a source — `l40s.yaml` had NVIDIA's
with-sparsity FLOPS where every other device file uses dense (D-019).

---

## `specdecode-bench`

Xiaoxuan Liu, Jiaxiang Yu, Jongseok Park, Ion Stoica, Alvin Cheung.
**"Speculative Decoding: Performance or Illusion?"** arXiv:2601.11580.
<https://arxiv.org/abs/2601.11580> · <https://specdecode-bench.github.io/>

First systematic study of speculative decoding on production vLLM. Covers n-gram, EAGLE,
EAGLE-3, draft-model and MTP across Llama-3.1-8B, Llama-3-70B, Qwen3-8B and
GLM-4.5-Air-106B, six workloads, batch sizes 1–128 (512 for profiling), all on NVIDIA H100.

Used for:
- Per-position acceptance ground truth (`data/llama3.1-8B/combined_*.jsonl` in
  `github.com/SpecDecode-Bench/simulator`).
- The speedup-vs-batch-size curve: EAGLE **1.96x at B=1 → 1.21x at B=128**.
- The qualitative findings that verification dominates execution time, and that acceptance
  length varies markedly across positions, requests and datasets.

⚠ **Not vendored.** That repository carries no LICENSE file, so its contents are all rights
reserved. `specsim validate` fetches it at run time into a local cache and never commits
it. See [DECISIONS.md](DECISIONS.md) D-004.

## `specdecode-bench-vllm`

`github.com/SpecDecode-Bench/vllm` — the authors' vLLM fork carrying their profiling
instrumentation. **Apache-2.0**, so adaptable with attribution, unlike the simulator repo.

## `eagle3-per-position`

EAGLE-3 published per-position **cumulative** acceptance rates at k=3: draft positions 1,
2 and 3 accepted approximately **75% / 55% / 41%** of the time.

Implies conditional alphas of **.750 / .733 / .745** and `E[tokens](3) = 2.71`. Note the
conditionals are nearly flat — this is the source of finding V-002 in
[VALIDATION.md](VALIDATION.md).

## `eagle3-accepted-length`

Reported acceptance lengths of ~**4.5–5.0** tokens per verification cycle for
Llama-3.1-8B at batch size 4, and acceptance rates of 0.80–0.88 on coding and
instruction-following tasks.

## `speedbench-domains`

SPEED-Bench: *A Unified and Diverse Benchmark for Speculative Decoding*, arXiv:2604.09557.
<https://arxiv.org/abs/2604.09557>

Cross-domain accepted lengths over 11 domains: mean **2.77**, with code **3.16**, math
**3.12**, RAG **3.11**, multilingual **3.07**.

Used to set `AcceptanceProfile.domain_spread_rel`. The spread between the overall mean and
the strongest domains is roughly ±15% of the mean, which is why that is the default
relative half-width when only a published point estimate is available. Cross-domain
variation is substantially larger than sampling error at realistic eval sizes, so this is
the *dominant* uncertainty term for any profile lacking raw counts.

## `vllm-dynamic-sd`

vLLM documentation: **Dynamic Speculative Decoding**.
<https://docs.vllm.ai/en/latest/features/speculative_decoding/dynamic_speculative_decoding/>

Source of the `num_speculative_tokens_per_batch_size` schema — a list of
`[start_bs, end_bs, optimal_K]` entries, with `K=0` disabling speculation for that range.
Documented example: `[[1,64,3],[65,128,1],[129,512,0]]`.

Constraints recorded from this page and modelled by specsim:
- **Not compatible with `--data-parallel-size > 1`** — vLLM silently falls back to the
  static `num_speculative_tokens`. specsim warns whenever it emits a table.
- Full CUDA graphs require Model Runner V2; MRv1 is piecewise only.
- Tested primarily with Eagle, Eagle-3 and DFlash.

**The page gives no methodology for choosing the K values.** That gap is specsim's reason
to exist.

## `vidur`

Amey Agrawal et al. **"Vidur: A Large-Scale Simulation Framework for LLM Inference."**
MLSys 2024. arXiv:2405.05465. <https://arxiv.org/abs/2405.05465>

Estimates inference latency with **<9% error**. Vidur-Search finds the best deployment
config for LLaMA2-70B in ~1 hour on a CPU, against ~42K GPU-hours (~$218K) for
deployment-based exploration. Used in the README comparison table.

## `aiconfigurator`

**"AIConfigurator: Lightning-Fast Configuration Optimization for Multi-Framework LLM
Serving."** arXiv:2601.06288. NVIDIA, part of the Dynamo stack.
<https://docs.nvidia.com/dynamo/latest/performance/aiconfigurator.html>

Reports **6–12% MAPE on TPOT** across dense and MoE architectures, using pre-measured
per-layer tables (attention, FFN, communication, memory) rather than analytic models.
Used in the README comparison table.

## `sdsl`

**"Speculative Decoding Scaling Laws: Throughput Optimization Made Simple."**
arXiv:2603.11053. Connects pre-trained LLM hyperparameters to throughput efficiency of an
SD-based inference system analytically.

## `nightjar`, `dsde`

Nightjar (arXiv:2512.22420) and DSDE (arXiv:2509.01083) — dynamic/adaptive speculative
decoding, including proactively disabling SD under load and offloading the draft model to
CPU to reclaim KV cache. Cited as prior art for load-dependent `k`, so specsim does not
present that as a discovery.
