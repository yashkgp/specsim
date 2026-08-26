# Self-measured ProfileDB

`l40s-llama31-8b-20260826.sqlite` — the first `Provenance.SELF_MEASURED` data in specsim.

| | |
|---|---|
| device | NVIDIA L40S 48GB (`g6e.2xlarge`, us-east-2), driver 595.91.07 |
| model | Llama-3.1-8B-Instruct, weights from the ungated NousResearch mirror |
| engine | vLLM 0.27.1, `TRITON_ATTN`, bf16 weights, bf16 KV, no prefix caching |
| clocks | locked at 2520 MHz (D-013 — unlocked clocks invalidate the intervals) |
| points | 30 fit, 9 holdout, 15 prefill, 11 verify |
| cost | about $0.60 of metered time |

Reproduce the analysis with:

```bash
python -m specsim.profile --fake --device l40s --budget-usd 1 --hourly-usd 1
```

for the pipeline, or read the DB directly — `ProfileDB.open(path).step_samples(1)`.

**It is an L40S, not an H100.** No `p5.4xlarge` was obtainable in any of 19 availability
zones across six regions (D-014), so this measures the device specsim had, not the device
its literature-calibrated constants came from. Nothing here validates the H100 numbers in
`constants.py`, which remain `THIRD_PARTY`.
