# Self-measured ProfileDB

`l40s-llama31-8b-20260826.sqlite` — the whole of specsim's `Provenance.SELF_MEASURED`
tier. It ships inside the installed package, so a wheel installation and a git
checkout agree about what has been measured; `specsim info` lists it, and
`specsim.profile.db.bundled_profile_dbs()` returns its path.

| | |
|---|---|
| device | NVIDIA L40S 48GB (`g6e.2xlarge`, us-east-2), driver 595.91.07 |
| model | Llama-3.1-8B-Instruct, weights from the ungated NousResearch mirror |
| engine | vLLM 0.27.1, `TRITON_ATTN`, bf16 weights, bf16 KV, no prefix caching |
| clocks | locked at 2520 MHz (D-013 — unlocked clocks invalidate the intervals) |
| points | 30 fit, 9 holdout, 15 prefill, 11 mislabelled verify rows excluded from both fits |
| cost | about $0.60 of metered time; $3.65 including the seven launches that failed |

Open it directly — a provenance claim you cannot inspect is a badge, not a fact:

```bash
sqlite3 "$(python -c 'import specsim.profile.db as d; print(d.bundled_profile_dbs()[0])')" \
  "SELECT * FROM runs;"
```

or through the API, which applies the schema-version check:

```python
from specsim.profile.db import ProfileDB, bundled_profile_dbs

with ProfileDB.open(bundled_profile_dbs()[0]) as db:
    run = db.runs()[0]
    samples = db.step_samples(run.run_id, kind="decode", holdout=True)
```

Dry-run the pipeline that produced it, with no GPU:

```bash
python -m specsim.profile --fake --device l40s --budget-usd 1 --hourly-usd 1
```

## Two caveats that travel with these numbers

**It is an L40S, not an H100.** No `p5.4xlarge` was obtainable in any of 19 availability
zones across six regions (D-014), so this measures the device specsim had, not the device
its literature-calibrated constants came from. Nothing here validates the H100 numbers in
`constants.py`, which remain `THIRD_PARTY`. What it does validate is the *shape* of the
model — see VALIDATION.md.

**The `notes` column records `src=32957ea`, a commit that no longer exists.** History was
rewritten before the repo went public, to remove an employer's internal IAM role name that
a code comment had quoted (D-020). The sweep was run from what is now **`b53a3f9`**,
"profile: an acceptance-probe failure must not cost the fit". The stored string is left
untouched on purpose: a measurement artifact records what was true when the measurement was
taken, and silently editing it to match a rewritten history would make the DB agree with
the repo by making it disagree with the run.
