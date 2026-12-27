"""``python -m specsim.profile`` -- run a sweep and write a ProfileDB.

The entry point the GPU instance invokes. It is deliberately a thin wiring layer: pick a
backend, open the DB, run :func:`specsim.profile.collect.collect`, fit, and print. All of
the logic it calls is covered by the test suite against
:class:`~specsim.profile.backend.FakeBackend`, so the only thing new when this runs on real
hardware is the hardware.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.profile.acceptance_probe import (
    DEFAULT_DOMAINS,
    AcceptanceSource,
    FakeAcceptanceSource,
    domain_transfer_ratio,
    probe,
)
from specsim.profile.backend import Backend, FakeBackend
from specsim.profile.collect import BudgetGuard, collect
from specsim.profile.db import ProfileDB
from specsim.profile.fit import (
    FitError,
    evaluate_holdout,
    fit_linear_step_model,
    screen_decode_fit,
)


def _nvidia_smi(query: str) -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=20, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip().splitlines()[0].strip() or None


def _clocks_locked() -> bool:
    """Whether the GPU's graphics clock is pinned.

    Not cosmetic metadata: an unlocked sweep drifts, and drift does not widen specsim's
    intervals, it invalidates them (D-013). Recorded per run so a DB can never silently
    claim calibration it does not have.
    """
    current = _nvidia_smi("clocks.applications.graphics")
    return bool(current) and current not in {"[N/A]", "[Not Supported]"}


def _run_notes(extra: str | None, hf_repo: str) -> str:
    """Measurement conditions worth carrying with the numbers forever."""
    import os

    parts = [f"weights={hf_repo}"]
    backend = os.environ.get("VLLM_ATTENTION_BACKEND")
    parts.append(f"attn_backend={backend or 'auto-selected'}")
    if extra:
        parts.append(extra)
    return "; ".join(parts)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m specsim.profile")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument(
        "--hf-repo", default=None,
        help=(
            "HuggingFace repo to load weights from, when it differs from --model. "
            "--model stays the specsim spec id, so the run is still labelled with the "
            "canonical model; this only says where the bytes come from. Needed because "
            "meta-llama/* is gated behind manual approval, while faithful mirrors of the "
            "same architecture are not -- see model/configs/PROVENANCE.md, which already "
            "sources the vendored config the same way."
        ),
    )
    p.add_argument("--device", default="h100_sxm")
    p.add_argument("--db", type=Path, default=Path("profile.sqlite"))
    p.add_argument("--budget-usd", type=float, required=True)
    p.add_argument("--hourly-usd", type=float, required=True)
    p.add_argument(
        "--kv-dtypes", default="bf16",
        help="One KV cache dtype per run. Start a separate run for each dtype.",
    )
    p.add_argument("--resume-run", type=int, default=None)
    p.add_argument(
        "--fake", action="store_true",
        help="use FakeBackend -- a dry run of the whole pipeline with no GPU",
    )
    p.add_argument("--skip-acceptance", action="store_true")
    p.add_argument(
        "--notes", default=None,
        help=(
            "Free text stored on the run row. Use it for measurement conditions that "
            "change what the coefficients mean -- the attention backend above all, since "
            "FlashInfer and Triton kernels reach different fractions of peak."
        ),
    )
    p.add_argument("--json-out", type=Path, default=None)
    args = p.parse_args(argv)

    device = load_device(args.device)
    model = load_model(args.model)
    kv_dtypes = tuple(x.strip() for x in args.kv_dtypes.split(",") if x.strip())
    if len(kv_dtypes) != 1:
        p.error("--kv-dtypes requires exactly one dtype per run")
    hf_repo = args.hf_repo or args.model
    if hf_repo != args.model:
        print(f"spec: {args.model}\nweights: {hf_repo} (architecture-identical mirror)")

    if args.fake:
        backend: Backend = FakeBackend(kv_cache_dtype=kv_dtypes[0])
        locked = True
    else:
        from specsim.profile.backend import VllmBackend

        backend = VllmBackend(hf_repo, kv_dtype=kv_dtypes[0])
        locked = _clocks_locked()
        if not locked:
            print(
                "WARNING: GPU clocks are not locked. Coefficients will still be fitted, "
                "but their intervals are not trustworthy -- see D-013. Run "
                "'nvidia-smi -lgc <clock>' and restart for a calibrated DB.",
                file=sys.stderr,
            )

    budget = BudgetGuard(budget_usd=args.budget_usd, hourly_usd=args.hourly_usd)
    print(
        f"budget ${args.budget_usd:.2f} at ${args.hourly_usd:.3f}/h "
        f"= {budget.total_s / 60:.0f} min of instance time"
    )

    with ProfileDB.open(args.db) as db:
        run_id = args.resume_run or db.start_run(
            started_utc=datetime.now(UTC).isoformat(),
            device=args.device,
            model_hf_id=args.model,
            vllm_version=backend.vllm_version,
            specsim_version="0.1.0.dev0",
            clocks_locked=locked,
            gpu_name=_nvidia_smi("name"),
            driver_version=_nvidia_smi("driver_version"),
            notes=_run_notes(args.notes, hf_repo),
        )

        try:
            report = collect(
                backend, db, run_id=run_id, model=model, device=device,
                budget=budget, kv_dtypes=kv_dtypes,
            )
        finally:
            # Release the timing engine before starting the acceptance engine.
            backend.close()
        print("\n" + report.summary())

        result: dict[str, object] = {"run_id": run_id, "spent_usd": budget.spent_usd()}

        training = db.step_samples(run_id, kind="decode", holdout=False)
        if not args.fake:
            training, excluded = screen_decode_fit(training, model, device)
            result["excluded_from_fit"] = excluded
            for reason in excluded:
                print(f"Excluded from fit: {reason}", file=sys.stderr)

        try:
            fit = fit_linear_step_model(
                training,
                device_name=args.device, clocks_locked=locked,
            )
        except FitError as exc:
            print(f"\nFIT FAILED: {exc}", file=sys.stderr)
            result["fit_error"] = str(exc)
        else:
            print("\n" + fit.summary())
            result["fit"] = {
                k: {"mean": v.mean, "lo": v.lo, "hi": v.hi}
                for k, v in fit.coefficients().items()
            }
            result["r_squared"] = fit.r_squared

            holdout_rows = db.step_samples(run_id, kind="decode", holdout=True)
            if holdout_rows:
                ho = evaluate_holdout(fit, holdout_rows)
                print("\n" + ho.summary(target_mape=0.10))
                result["holdout"] = {"mape": ho.mape, "coverage": ho.coverage,
                                     "n": ho.n_samples}

        if not args.skip_acceptance:
            print("\n[acceptance]")
            # Last and least valuable stage, and the one that starts a second engine and
            # fetches third-party datasets -- so it has the most ways to fail. It must not
            # take the fit down with it: by this point the coefficients are already
            # committed, and losing the JSON summary to a dataset download would be the
            # same value inversion D-016 fixed in collect.
            try:
                source: AcceptanceSource
                if args.fake:
                    source = FakeAcceptanceSource()
                else:
                    from specsim.profile.acceptance_probe import VllmAcceptanceSource

                    source = VllmAcceptanceSource(
                        hf_repo,
                        proposer_config={"method": "ngram", "num_speculative_tokens": 5,
                                         "prompt_lookup_max": 4},
                    )
                results = probe(
                    source, db, run_id=run_id,
                    target_model=args.model,
                    proposers=("ngram",), domains=DEFAULT_DOMAINS,
                )
            except Exception as exc:  # reported, never swallowed
                print(f"  acceptance probe failed: {exc!r}", file=sys.stderr)
                result["acceptance_error"] = repr(exc)
                results = []
            if results:
                ratio = domain_transfer_ratio(results, "ngram")
                print(f"  n-gram alpha_1 spread across domains: {ratio:.2f}x "
                      f"(V-002 measured 4.1x on published traces)")
                result["ngram_domain_ratio"] = ratio

    if args.json_out:
        args.json_out.write_text(json.dumps(result, indent=2))
    print(f"\nspent ${budget.spent_usd():.2f} of ${args.budget_usd:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
