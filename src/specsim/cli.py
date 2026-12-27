"""specsim command line."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import click

from specsim import REPLICATES_VLLM, __version__
from specsim.cost.analytic import CALIBRATED_DEVICE
from specsim.hw.device import UnknownDeviceError, available_devices, load_device
from specsim.model.spec import (
    UnknownModelError,
    UnsupportedArchitectureError,
    bundled_models,
    load_model,
)
from specsim.report.advise import RefusedError, advice_to_dict, advise, check_calibration
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.spec_decode.step_model import optimal_k_curve
from specsim.types import SLO, DeviceSpec, ModelSpec
from specsim.validate.fetch import (
    TRACE_DATASETS,
    FetchUnavailableError,
    fetch_acceptance_trace,
)
from specsim.validate.traces import load_trace_stats
from specsim.workload.traces import load_workload

PROPOSER_TO_TRACE_KEY = {"eagle3": "eagle", "ngram": "ngram"}


@click.group(context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="specsim")
def main() -> None:
    """Configuration recommender for vLLM deployments.

    specsim computes the num_speculative_tokens_per_batch_size table for your model,
    GPUs, traffic and latency targets. Use replay to check the bundled experiment offline.
    """


def _checked_device(name: str, allow_analytic: bool) -> DeviceSpec:
    try:
        device = load_device(name)
        check_calibration(device, allow_analytic)
    except UnknownDeviceError as exc:
        raise click.ClickException(str(exc)) from exc
    except RefusedError as exc:
        raise click.UsageError(str(exc)) from exc
    return device


def _checked_model(name: str) -> ModelSpec:
    try:
        return load_model(name)
    except (UnknownModelError, UnsupportedArchitectureError) as exc:
        raise click.ClickException(str(exc)) from exc


def _load_profile(
    trace: str, proposer: str, target_model: str
) -> AcceptanceProfile | None:
    """Load a measured acceptance profile, or return None when speculation is off."""
    if proposer == "off":
        return None
    key = PROPOSER_TO_TRACE_KEY.get(proposer)
    if key is None:
        raise click.ClickException(
            f"no measured acceptance profile is available for proposer {proposer!r}. "
            f"Measured profiles exist for {sorted(PROPOSER_TO_TRACE_KEY)}; specsim will "
            "not synthesise an acceptance curve."
        )
    if trace not in TRACE_DATASETS:
        raise click.ClickException(
            f"acceptance profiles are measured per workload, and {trace!r} has none. "
            f"Measured workloads: {', '.join(TRACE_DATASETS)}."
        )
    try:
        path = fetch_acceptance_trace(trace)
    except FetchUnavailableError as exc:
        raise click.ClickException(str(exc)) from exc
    return load_trace_stats(path, key).to_profile(target_model=target_model)


@main.command()
@click.option("--model", required=True, help="HF model id, or a path to a local snapshot.")
@click.option("--gpus", default=1, show_default=True, help="GPUs available on one node.")
@click.option("--device", required=True, help=f"One of: {', '.join(available_devices())}")
@click.option("--trace", default="sharegpt", show_default=True, help="Workload.")
@click.option("--qps", default=8.0, show_default=True, help="Target queries per second.")
@click.option("--ttft", type=float, default=None, help="TTFT p90 target, ms.")
@click.option("--tpot", type=float, default=None, help="TPOT p90 target, ms.")
@click.option(
    "--proposers",
    default="off,eagle3",
    show_default=True,
    help="One speculative proposer (eagle3 or ngram), optionally with off.",
)
@click.option("--prefix-cache-hit-rate", default=0.0, show_default=True)
@click.option(
    "--allow-analytic",
    is_flag=True,
    help="Permit datasheet-roofline answers on uncalibrated hardware. Stamps results "
    "LOW CONFIDENCE.",
)
@click.option(
    "--data-parallel",
    is_flag=True,
    help="Declare that you run with --data-parallel-size > 1, which makes vLLM ignore the "
    "dynamic table.",
)
@click.option("--current-flags", default="", help="Your existing vllm serve args, to diff.")
@click.option("--json", "as_json", is_flag=True, help="Machine-readable output.")
def advise_cmd(
    model: str,
    gpus: int,
    device: str,
    trace: str,
    qps: float,
    ttft: float | None,
    tpot: float | None,
    proposers: str,
    prefix_cache_hit_rate: float,
    allow_analytic: bool,
    data_parallel: bool,
    current_flags: str,
    as_json: bool,
) -> None:
    """Recommend a config and print suggested vllm serve flags."""
    dev = _checked_device(device, allow_analytic)
    spec = _checked_model(model)
    proposer_list = tuple(p.strip() for p in proposers.split(",") if p.strip())
    spec_proposers = [p for p in proposer_list if p != "off"]
    if not proposer_list or len(spec_proposers) > 1:
        raise click.UsageError(
            "Use --proposers off or one speculative proposer, optionally with off. "
            "Run eagle3 and ngram separately so each uses its own acceptance measurements."
        )
    profile = _load_profile(trace, spec_proposers[0], spec.hf_id) if spec_proposers else None
    try:
        shapes = load_workload(trace)
    except (FetchUnavailableError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc

    try:
        advice = advise(
            spec, dev,
            gpus=gpus, qps=qps,
            slo=SLO(ttft_ms_p90=ttft, tpot_ms_p90=tpot),
            profile=profile,
            request_shapes=shapes,
            prefix_cache_hit_rate=prefix_cache_hit_rate,
            allow_analytic=allow_analytic,
            proposers=proposer_list,
            data_parallel=data_parallel,
        )
    except RefusedError as exc:
        click.echo(str(exc), err=True)
        sys.exit(2)

    if as_json:
        payload = advice_to_dict(advice)
        if current_flags:
            from specsim.report.emit import flag_diff, serve_flags

            recommended = serve_flags(spec.hf_id, advice.top.cfg, advice.table)
            payload["flag_diff"] = [c.render() for c in flag_diff(current_flags, recommended)]
        click.echo(json.dumps(payload, indent=2))
        return

    click.echo(advice.render())
    if current_flags:
        from specsim.report.emit import flag_diff, serve_flags

        recommended = serve_flags(spec.hf_id, advice.top.cfg, advice.table)
        changes = flag_diff(current_flags, recommended)
        click.echo("")
        if changes:
            click.echo("Diff vs your current flags:")
            for change in changes:
                click.echo(f"  {change.render()}")
        else:
            click.echo("Your current flags already match the recommendation.")


@main.command("curve")
@click.option("--model", required=True)
@click.option("--device", default="h100_sxm", show_default=True)
@click.option("--trace", default="gsm8k", show_default=True)
@click.option("--proposer", default="eagle3", show_default=True)
@click.option("--tp", default=1, show_default=True)
@click.option("--kv-len", default=0, help="Average KV length; 0 derives it from the trace.")
@click.option("--allow-analytic", is_flag=True, help="Allow uncalibrated roofline bounds.")
def curve_cmd(
    model: str, device: str, trace: str, proposer: str, tp: int, kv_len: int,
    allow_analytic: bool,
) -> None:
    """Print the optimal-k-versus-concurrency curve and the table it produces."""
    from specsim.report.emit import dynamic_sd_table
    from specsim.types import DeployConfig

    dev = _checked_device(device, allow_analytic)
    spec = _checked_model(model)
    profile = _load_profile(trace, proposer, spec.hf_id)
    if profile is None:
        raise click.ClickException("curve requires a speculative proposer")

    if kv_len == 0:
        shapes = load_workload(trace)
        kv_len = int(
            sum(p + o / 2 for p, o in shapes) / len(shapes)
        )

    cfg = DeployConfig(
        tp_size=tp, max_num_seqs=256, max_num_batched_tokens=8192, dtype="bf16",
        kv_dtype="bf16", gpu_memory_utilization=0.90, enable_prefix_caching=True,
        proposer=proposer, num_speculative_tokens=min(3, profile.max_k),
    )
    points = optimal_k_curve(
        spec, dev, cfg, profile, avg_kv_len=kv_len, k_max=min(8, profile.max_k)
    )

    if dev.name != CALIBRATED_DEVICE:
        click.echo("LOW CONFIDENCE: uncalibrated device, using datasheet roofline bounds.")
    click.echo(
        f"{spec.hf_id} on {dev.name} tp={tp}, {proposer} acceptance measured on "
        f"'{trace}', avg_kv_len={kv_len}"
    )
    click.echo(f"{'batch':>7} {'best k':>7} {'speedup':>18} {'verify share':>13}")
    for point in points:
        click.echo(
            f"{point.batch_size:7d} {point.best_k:7d} "
            f"{point.speedup.format(precision=3):>18} {point.verify_share * 100:12.0f}%"
        )
    table = dynamic_sd_table(points, max_batch_size=cfg.max_num_seqs)
    click.echo("")
    click.echo("num_speculative_tokens_per_batch_size:")
    click.echo("  " + json.dumps([list(t) for t in table]))


@main.command("replay")
def replay_cmd() -> None:
    """Refit the bundled decode timings and score the original holdout offline."""
    from specsim.profile.db import ProfileDB, bundled_profile_dbs
    from specsim.profile.fit import evaluate_holdout, fit_linear_step_model, screen_decode_fit

    paths = bundled_profile_dbs()
    if not paths:
        raise click.ClickException("no bundled profile databases found")
    for path in paths:
        with ProfileDB.open(path) as db:
            for run in db.runs():
                click.echo(f"{run.device} / {run.model_hf_id} / vLLM {run.vllm_version}")
                train = db.step_samples(run.run_id, kind="decode", holdout=False)
                holdout = db.step_samples(run.run_id, kind="decode", holdout=True)
                screened, reasons = screen_decode_fit(
                    train, load_model(run.model_hf_id), load_device(run.device)
                )
                for reason in reasons:
                    click.echo(f"Excluded only from screened fit: {reason}")
                for label, rows in (("Original", train), ("Screened", screened)):
                    fit = fit_linear_step_model(
                        rows, device_name=run.device, clocks_locked=run.clocks_locked
                    )
                    click.echo(f"{label} fit ({fit.n_samples} points)")
                    click.echo(evaluate_holdout(fit, holdout).summary())


@main.command("info")
def info_cmd() -> None:
    """What specsim knows, and how much of it is measured."""
    from specsim.profile.db import ProfileDB, bundled_profile_dbs

    click.echo(f"specsim {__version__}  (replicates vLLM {REPLICATES_VLLM})")
    click.echo("")
    click.echo("Devices with hardware parameters (datasheet only):")
    for name in available_devices():
        mark = "  [calibrated operator model]" if name == CALIBRATED_DEVICE else ""
        click.echo(f"  {name}{mark}")
    click.echo("")
    click.echo("Models with bundled architecture configs:")
    for name in bundled_models():
        click.echo(f"  {name}")
    click.echo("")
    click.echo("Measured acceptance profiles (fetched at run time, not vendored):")
    for name in TRACE_DATASETS:
        click.echo(f"  {name}  (eagle, ngram)")
    click.echo("")
    click.echo("Self-measured profile DBs (Provenance.SELF_MEASURED):")
    dbs = bundled_profile_dbs()
    if not dbs:
        click.echo("  none")
    for path in dbs:
        click.echo(f"  {path.name}")
        with ProfileDB.open(path) as db:
            for run in db.runs():
                clocks = "clocks locked" if run.clocks_locked else "CLOCKS UNLOCKED"
                click.echo(
                    f"    {run.gpu_name or run.device} / {run.model_hf_id} / "
                    f"vLLM {run.vllm_version} / {clocks}"
                )
                click.echo(
                    f"    {len(db.step_samples(run.run_id))} step samples, "
                    f"measured {run.started_utc[:10]}"
                )
    click.echo("")
    # The distinction the provenance axis exists to preserve. Only one device was ever
    # measured here, and it is not the one the shipped operator model describes -- so a
    # bare "has self-measured data" line would be true and still mislead.
    click.echo(
        f"The {CALIBRATED_DEVICE} operator model is NOT self-measured: it is fitted to\n"
        "published third-party numbers. No H100 was obtainable (DECISIONS.md D-014).\n"
        "See VALIDATION.md and CITATIONS.md."
    )


@main.command("validate")
@click.option(
    "--golden", type=click.Path(exists=True, file_okay=False, resolve_path=True),
    help="Directory with acceptance.yaml and speedup.yaml (defaults to bundled).",
)
def validate_cmd(golden: str | None) -> None:
    """Check specsim against published third-party measurements."""
    import subprocess

    # The validation suite is tests, and tests are not shipped in the wheel -- so for a
    # `pip install specsim-vllm` user this directory does not exist. Saying so beats
    # handing pytest a path that is not there and surfacing its "file or directory not
    # found" as though specsim had failed a check.
    root = Path(__file__).parents[2]
    suite = root / "tests" / "validation"
    if not suite.is_dir():
        raise click.ClickException(
            "the validation suite is not part of the installed package -- it asserts "
            "against third-party data fetched at run time, so it lives in the "
            "repository. Reproduce it with:\n"
            "  git clone https://github.com/yashkgp/specsim && cd specsim\n"
            "  uv run --extra dev pytest tests/validation -v"
        )
    args = [sys.executable, "-m", "pytest", str(suite), "-v"]
    if golden:
        args.extend(["--golden", golden])
    raise SystemExit(subprocess.call(args, cwd=root))


main.add_command(advise_cmd, name="advise")

if __name__ == "__main__":
    main()
