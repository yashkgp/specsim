"""Regenerate the README chart with `uv run --with matplotlib python scripts/plot_holdout.py`."""

from pathlib import Path

import matplotlib.pyplot as plt

from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.profile.db import ProfileDB, bundled_profile_dbs
from specsim.profile.fit import evaluate_holdout, fit_linear_step_model, screen_decode_fit

path = next(p for p in bundled_profile_dbs() if p.name == "l40s-llama31-8b-20260826.sqlite")
with ProfileDB.open(path) as db:
    run = db.runs()[0]
    train = db.step_samples(run.run_id, kind="decode", holdout=False)
    test = sorted(db.step_samples(run.run_id, kind="decode", holdout=True),
                  key=lambda s: (s.batched_tokens, s.kv_tokens))

screened, _ = screen_decode_fit(train, load_model(run.model_hf_id), load_device(run.device))
fig, ax = plt.subplots(figsize=(10, 5.3))
fig.subplots_adjust(left=0.19, right=0.94, bottom=0.13, top=0.77)
fig.text(0.04, 0.91, "Decode step error on nine held-out batches", size=20,
         color="#112a46", weight="bold")
fig.text(0.04, 0.846, "NVIDIA L40S   /   Llama 3.1 8B   /   vLLM 0.27.1",
         size=11, color="#425b71")
for label, rows, color, marker in [
    ("Original", train, "#2155a4", "o"), ("Screened", screened, "#c4531b", "D")
]:
    fit = fit_linear_step_model(rows, device_name=run.device, clocks_locked=run.clocks_locked)
    errors = [
        100 * (fit.model.forward_time(s.batched_tokens, s.kv_tokens).mean / s.median_s - 1)
        for s in test
    ]
    mape = evaluate_holdout(fit, test).mape
    ax.scatter(errors, range(len(test)), s=80, color=color, marker=marker, zorder=3,
               label=f"{label}  ·  {mape:.2%} MAPE")
ax.legend(loc="lower right", bbox_to_anchor=(1.04, 1.05), ncol=2, frameon=False)
ax.set_yticks(range(len(test)), [f"{s.batched_tokens:3}    {s.kv_tokens:6,}" for s in test],
              fontfamily="monospace")
fig.text(0.042, 0.785, "Batch   KV tokens", weight="bold", color="#425b71")
ax.invert_yaxis()
ax.set_xticks(range(-6, 3), [f"{n}%" for n in range(-6, 3)])
ax.axvline(0, color="#678096", lw=1.3)
ax.set_xlabel("Signed error relative to measured step time  ·  negative means faster than measured",
              labelpad=11, color="#425b71")
ax.grid(axis="y", color="#e3ebf1", lw=1.5)
ax.spines[:].set_visible(False)
ax.tick_params(length=0, pad=8, colors="#243f59")
fig.savefig(Path(__file__).resolve().parents[1] / "docs" / "l40s-holdout.png", dpi=160)
