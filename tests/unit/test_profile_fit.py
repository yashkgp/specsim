"""The fit must recover coefficients it was not told.

This is the test that matters before renting a GPU. :class:`FakeBackend` generates step
times from ground-truth coefficients chosen here; if the least-squares path cannot get
them back on synthetic data, it will not get them back on an H100 either -- and finding
that out at $8.944/h is the expensive way to learn it.
"""

from __future__ import annotations

import math

import pytest

from specsim.constants import CI_Z_90
from specsim.profile.backend import FakeBackend
from specsim.profile.db import StepSample
from specsim.profile.fit import (
    FitError,
    back_out_efficiencies,
    evaluate_holdout,
    fit_linear_step_model,
)

TRUE_FIXED = 5.886e-03
TRUE_KV = 3.926e-08
TRUE_COMPUTE = 2.101e-05


def _samples(
    noise_rel: float = 0.0,
    holdout: bool = False,
    correlated: bool = False,
    seed: int = 0,
) -> list[StepSample]:
    """Grid mirroring collect.py's, generated from known truth."""
    backend = FakeBackend(
        c_fixed=TRUE_FIXED, c_kv=TRUE_KV, c_compute=TRUE_COMPUTE, noise_rel=noise_rel,
        correlated_noise=correlated, seed=seed,
    )
    out: list[StepSample] = []
    batches = (3, 12, 48, 192) if holdout else (1, 2, 4, 8, 16, 32, 64, 128, 256)
    contexts = (256, 1024, 4096) if holdout else (128, 512, 2048, 8192)
    for batch in batches:
        for ctx in contexts:
            t = backend.time_decode_step(batch=batch, prompt_len=ctx, gen_tokens=64)
            out.append(
                StepSample(
                    kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=batch,
                    kv_tokens=batch * (ctx + 32), n_steps=64, median_s=t.median_s,
                    p10_s=t.p10_s, p90_s=t.p90_s, holdout=holdout,
                )
            )
    return out


def test_recovers_ground_truth_exactly_without_noise():
    fit = fit_linear_step_model(_samples(noise_rel=0.0), device_name="h100_sxm")
    assert fit.model.c_fixed.mean == pytest.approx(TRUE_FIXED, rel=1e-9)
    assert fit.model.c_kv.mean == pytest.approx(TRUE_KV, rel=1e-9)
    assert fit.model.c_compute.mean == pytest.approx(TRUE_COMPUTE, rel=1e-9)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-12)


def test_recovers_ground_truth_under_realistic_noise():
    fit = fit_linear_step_model(_samples(noise_rel=0.01), device_name="h100_sxm")
    assert fit.model.c_fixed.mean == pytest.approx(TRUE_FIXED, rel=0.05)
    assert fit.model.c_kv.mean == pytest.approx(TRUE_KV, rel=0.05)
    assert fit.model.c_compute.mean == pytest.approx(TRUE_COMPUTE, rel=0.05)
    assert fit.r_squared > 0.99


def test_coefficients_are_tagged_self_measured():
    """The whole point of the exercise: a tier that is empty by construction in v0.1."""
    from specsim.types import Fidelity, Provenance

    fit = fit_linear_step_model(_samples(noise_rel=0.01), device_name="h100_sxm")
    for name, est in fit.coefficients().items():
        assert est.provenance is Provenance.SELF_MEASURED, name
        assert est.fidelity is Fidelity.MEASURED, name
        assert est.sources == ("self:h100_sxm",), name


TRIALS = 40


def _coverage(correlated: bool) -> dict[str, float]:
    """Fraction of independent sweeps whose 90% interval contains the true coefficient."""
    hits = {"c_fixed": 0, "c_kv": 0, "c_compute": 0}
    truth = {"c_fixed": TRUE_FIXED, "c_kv": TRUE_KV, "c_compute": TRUE_COMPUTE}
    for seed in range(TRIALS):
        fit = fit_linear_step_model(
            _samples(noise_rel=0.01, correlated=correlated, seed=seed),
            device_name="h100_sxm",
        )
        for name, est in fit.coefficients().items():
            if est.lo <= truth[name] <= est.hi:
                hits[name] += 1
    return {k: v / TRIALS for k, v in hits.items()}


def test_interval_coverage_is_calibrated_under_iid_noise():
    """Coverage, measured over many sweeps -- not "does this one interval cover".

    A single 90% interval is *supposed* to miss one time in ten, so asserting that three
    of them all cover would be a flaky test asserting a 0.73-probability event. What is
    worth checking is the rate: intervals that cover far too often are as wrong as ones
    that cover too rarely, because an over-wide interval hides error rather than
    reporting it. The band is loose because 40 trials cannot pin 0.90 tightly -- at true
    90%, 40 draws put a 99% binomial range at roughly [0.75, 1.0].
    """
    coverage = _coverage(correlated=False)
    for name, rate in coverage.items():
        assert 0.70 <= rate <= 1.0, f"{name} covered {rate:.0%} over {TRIALS} sweeps"
    assert sum(coverage.values()) / 3 >= 0.80, coverage


def test_correlated_noise_undercovers():
    """Encode the caveat as a property instead of asserting it in a docstring.

    On real hardware, errors at nearby operating points are correlated *with* the
    regressors -- shared clocks, thermal state, memory pressure. OLS standard errors
    assume they are not, so the reported intervals are too tight. Documented in
    ``fit.py`` and in D-002; demonstrated here so a future refactor cannot quietly claim
    otherwise.
    """
    iid = _coverage(correlated=False)
    correlated = _coverage(correlated=True)
    mean_iid = sum(iid.values()) / 3
    mean_corr = sum(correlated.values()) / 3

    assert mean_iid >= 0.80, f"IID coverage regressed to {mean_iid:.0%}"
    # Not a marginal effect: measured at ~14% against a nominal 90%. Clock drift during a
    # sweep does not widen the error bars, it invalidates them.
    assert mean_corr < 0.40, (
        f"drift coverage is {mean_corr:.0%}; this test exists to record that unlocked "
        "clocks destroy interval calibration. If it improved, find out why before "
        "relaxing the operational requirement to lock clocks."
    )
    # The point estimates survive; it is only the intervals that overpromise.
    fit = fit_linear_step_model(
        _samples(noise_rel=0.01, correlated=True), device_name="h100_sxm"
    )
    assert fit.model.c_compute.mean == pytest.approx(TRUE_COMPUTE, rel=0.05)


def test_unlocked_clock_widening_constant_is_not_sufficient_for_drift():
    """Records that ``UNLOCKED_CLOCK_CI_WIDENING`` does not cover a drifting sweep.

    The constant is 1.5. Under the drift model in :class:`FakeBackend` a factor of about
    5 is needed to restore 90% coverage; 1.5 gets to roughly a third. The exact figure
    depends on real hardware drift and is not asserted -- what is asserted is the
    direction, because the constant's docstring implies it makes an unlocked-clock DB
    usable and at this magnitude it does not.
    """
    from specsim.constants import UNLOCKED_CLOCK_CI_WIDENING

    truth = {"c_fixed": TRUE_FIXED, "c_kv": TRUE_KV, "c_compute": TRUE_COMPUTE}
    hits = total = 0
    for seed in range(TRIALS):
        fit = fit_linear_step_model(
            _samples(noise_rel=0.01, correlated=True, seed=seed), device_name="h100_sxm"
        )
        for name, est in fit.coefficients().items():
            half = (est.hi - est.lo) / 2 * UNLOCKED_CLOCK_CI_WIDENING
            hits += (est.mean - half) <= truth[name] <= (est.mean + half)
            total += 1
    assert hits / total < 0.75, (
        f"{UNLOCKED_CLOCK_CI_WIDENING}x widening now reaches {hits / total:.0%} coverage. "
        "If this passes 75%, revisit the constant and VALIDATION.md together."
    )


def test_unlocked_clocks_widen_intervals():
    locked = fit_linear_step_model(
        _samples(noise_rel=0.01), device_name="h100_sxm", clocks_locked=True
    )
    unlocked = fit_linear_step_model(
        _samples(noise_rel=0.01), device_name="h100_sxm", clocks_locked=False
    )
    locked_w = locked.model.c_compute.hi - locked.model.c_compute.lo
    unlocked_w = unlocked.model.c_compute.hi - unlocked.model.c_compute.lo
    assert unlocked_w == pytest.approx(locked_w * 1.5, rel=1e-9)


def test_holdout_mape_is_small_when_the_model_is_right():
    fit = fit_linear_step_model(_samples(noise_rel=0.01), device_name="h100_sxm")
    result = evaluate_holdout(fit, _samples(noise_rel=0.01, holdout=True))
    assert result.n_samples == 12
    assert result.mape < 0.10, result.summary()
    assert result.meets(0.10)


def test_holdout_catches_a_wrong_model():
    """A model fitted to the wrong hardware must fail the holdout, not squeak through."""
    fit = fit_linear_step_model(_samples(noise_rel=0.0), device_name="h100_sxm")
    wrong = FakeBackend(
        c_fixed=TRUE_FIXED * 2.0, c_kv=TRUE_KV * 3.0, c_compute=TRUE_COMPUTE * 1.5
    )
    holdout = [
        StepSample(
            kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=b,
            kv_tokens=b * (ctx + 32), n_steps=64,
            median_s=wrong.time_decode_step(
                batch=b, prompt_len=ctx, gen_tokens=64
            ).median_s,
            p10_s=0.0, p90_s=0.0, holdout=True,
        )
        for b in (3, 12, 48) for ctx in (256, 1024)
    ]
    result = evaluate_holdout(fit, holdout)
    assert result.mape > 0.10
    assert not result.meets(0.10)


def test_too_few_samples_refuses():
    with pytest.raises(FitError, match="at least"):
        fit_linear_step_model(_samples()[:3], device_name="h100_sxm")


def test_singular_design_names_the_cause():
    """Sweeping batch without varying context leaves c_kv and c_compute inseparable."""
    backend = FakeBackend()
    samples = [
        StepSample(
            kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=b,
            kv_tokens=b * 512, n_steps=64,
            median_s=backend.time_decode_step(
                batch=b, prompt_len=512, gen_tokens=64
            ).median_s,
            p10_s=0.0, p90_s=0.0,
        )
        for b in (1, 2, 4, 8, 16, 32, 64, 128, 256)
    ]
    with pytest.raises(FitError, match=r"singular|not separable|independently"):
        fit_linear_step_model(samples, device_name="h100_sxm")


def test_holdout_coverage_needs_a_prediction_interval_not_a_confidence_interval():
    """Coverage of a *new observation* must include residual scatter, not just the fit.

    ``forward_time`` propagates coefficient uncertainty, which answers "where is the mean
    response?". Holdout coverage asks a different question -- "where will the next
    measurement land?" -- and a fresh measurement carries its own noise on top. The two
    add in quadrature.

    Getting this wrong is self-concealing: the better the fit, the tighter the
    mean-response band, and the *worse* coverage gets, so a model that is working
    perfectly reports a number that looks like a calibration failure. Measured over many
    independent trials rather than one, because a single 90% interval covering or not is
    a coin-flip-ish event and would make this test flaky by construction (D-013).
    """
    nominal, trials = 0.90, 40
    covered_pred = covered_mean_only = total = 0
    for seed in range(trials):
        fit = fit_linear_step_model(
            _samples(noise_rel=0.02, seed=seed), device_name="h100_sxm"
        )
        for s in _samples(noise_rel=0.02, holdout=True, seed=seed + 5_000):
            est = fit.model.forward_time(s.batched_tokens, s.kv_tokens)
            half_mean = max(est.hi - est.mean, est.mean - est.lo)
            half_pred = math.hypot(half_mean, CI_Z_90 * fit.residual_rel_std * est.mean)
            total += 1
            covered_mean_only += est.lo <= s.median_s <= est.hi
            covered_pred += est.mean - half_pred <= s.median_s <= est.mean + half_pred

    mean_only = covered_mean_only / total
    prediction = covered_pred / total
    assert prediction > mean_only + 0.20, (
        f"prediction interval {prediction:.0%} should be much wider-covering than the "
        f"mean-response interval {mean_only:.0%}"
    )
    assert 0.80 <= prediction <= 0.99, f"nominal {nominal:.0%}, got {prediction:.0%}"
    # And the shipped path must be the corrected one.
    fit = fit_linear_step_model(_samples(noise_rel=0.02), device_name="h100_sxm")
    assert evaluate_holdout(fit, _samples(noise_rel=0.02, holdout=True)).coverage >= 0.75


def test_every_specsim_kv_dtype_maps_to_something_vllm_accepts():
    """specsim's dtype names are not vLLM's, and passing them through fails at engine start.

    vLLM's CacheConfig.cache_dtype is a pydantic Literal. "bf16" -- specsim's own spelling
    everywhere else -- is not in it, so handing it over raises a validation error after
    the instance has already booted, installed vLLM and downloaded the weights. The map
    must therefore cover every dtype specsim itself understands, and must never emit a
    specsim-only name.
    """
    from specsim.hw.device import dtype_bytes
    from specsim.profile.backend import VLLM_KV_CACHE_DTYPE

    # Literal accepted by vllm 0.27.1 CacheConfig.cache_dtype, from its own error message.
    vllm_accepts = {
        "auto", "float16", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2", "fp8_inc",
        "fp8_ds_mla", "int4_per_token_head", "int8_per_token_head",
        "fp8_per_token_head", "nvfp4",
    }
    for specsim_name, vllm_name in VLLM_KV_CACHE_DTYPE.items():
        assert vllm_name in vllm_accepts, f"{specsim_name} -> {vllm_name} is not accepted"
        if specsim_name != "auto":
            dtype_bytes(specsim_name)  # must be a dtype specsim itself understands

    # The KV dtypes the sweep actually uses must be covered.
    for used in ("bf16", "fp8"):
        assert used in VLLM_KV_CACHE_DTYPE


def test_backing_out_an_impossible_efficiency_is_refused():
    """Nothing achieves more than peak, so >1 must raise rather than be reported.

    This is not hypothetical. c_compute fitted on decode-only points from the real L40S
    sweep implied 471 TFLOPS on a card whose dense bf16 peak is 181. Decode is
    memory-bound: the GEMM hides behind the weight read, so the additive roofline's
    c_compute is an effective marginal cost per token rather than the FLOPs-derived
    tensor-core term. Reported unguarded, it would have gone into VALIDATION.md as an
    efficiency above 100%.
    """
    fit = fit_linear_step_model(_samples(noise_rel=0.0), device_name="h100_sxm")
    with pytest.raises(FitError, match="physically impossible"):
        back_out_efficiencies(
            fit,
            derived_c_fixed=fit.model.c_fixed.mean,
            derived_c_kv=fit.model.c_kv.mean,
            # Twice the fitted value -> implies 2x peak.
            derived_c_compute=fit.model.c_compute.mean * 2.0,
        )
    # A physically possible set still comes back.
    out = back_out_efficiencies(
        fit,
        derived_c_fixed=fit.model.c_fixed.mean * 0.9,
        derived_c_kv=fit.model.c_kv.mean * 0.8,
        derived_c_compute=fit.model.c_compute.mean * 0.7,
    )
    assert [round(c.measured, 2) for c in out] == [0.9, 0.8, 0.7]


def test_weight_read_screen_only_excludes_dense_single_gpu_training_data():
    from dataclasses import replace

    from specsim.hw.device import load_device
    from specsim.model.spec import load_model
    from specsim.profile.fit import screen_decode_fit

    device = load_device("l40s")
    model = load_model("meta-llama/Llama-3.1-8B-Instruct")
    low = _samples()[0]
    protected = [replace(low, holdout=True), replace(low, tp_size=2), replace(low, kind="prefill")]
    kept, reasons = screen_decode_fit([low, *protected], model, device)
    assert kept == protected
    assert len(reasons) == 1
    moe = load_model("mistralai/Mixtral-8x7B-Instruct-v0.1")
    assert screen_decode_fit([low], moe, device) == ([low], [])
