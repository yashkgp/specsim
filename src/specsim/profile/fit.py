"""Least squares from measured step times to a :class:`LinearStepModel`.

This is the module that would move specsim's operator table from
:attr:`Provenance.THIRD_PARTY` to :attr:`Provenance.SELF_MEASURED`. It fits

    t = c_fixed + c_kv * kv_tokens + c_compute * batched_tokens

by ordinary least squares over :class:`~specsim.profile.db.StepSample` rows, and returns
coefficients with intervals derived from the residuals rather than from a literature
spread -- the first place in specsim where an interval comes from our own data.

Pure Python on purpose. specsim's runtime dependencies are ``pyyaml`` and ``click``; a
three-parameter normal-equation solve does not justify adding numpy to a tool whose whole
pitch is that it runs on a laptop with no GPU.

**Interval caveat, stated where it is easy to check.** Standard errors here assume
independent, identically-distributed residuals. Step times at nearby operating points
share clocks, thermal state and memory pressure, so they are positively correlated and
these intervals are, if anything, slightly too tight -- the same approximation D-002
already records for CI propagation, arriving by a different route.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from specsim.constants import CI_Z_90, UNLOCKED_CLOCK_CI_WIDENING
from specsim.cost.analytic import LinearStepModel
from specsim.profile.db import StepSample
from specsim.types import DeviceSpec, Estimate, Fidelity, ModelSpec, Provenance

MIN_SAMPLES = 8
"""Fewer than this and a three-parameter fit is not worth reporting an interval for."""


class FitError(RuntimeError):
    """The design matrix cannot support a three-parameter fit."""


@dataclass(frozen=True)
class FitResult:
    """A fitted step model plus the diagnostics needed to believe it."""

    model: LinearStepModel
    n_samples: int
    r_squared: float
    residual_std_s: float
    residual_rel_std: float
    """Standard deviation of the *relative* residuals, ``(y - yhat) / yhat``.

    Relative rather than absolute because step-time noise is multiplicative, which is
    the same fact that forced weighted least squares (D-013). This is the scale a
    prediction interval for a new observation has to add.
    """
    mape_in_sample: float
    """Mean absolute percentage error on the rows the fit used. A floor, not a claim."""

    def coefficients(self) -> dict[str, Estimate]:
        return {
            "c_fixed": self.model.c_fixed,
            "c_kv": self.model.c_kv,
            "c_compute": self.model.c_compute,
        }

    def summary(self) -> str:
        c = self.coefficients()
        return (
            f"n={self.n_samples}  R^2={self.r_squared:.4f}  "
            f"in-sample MAPE={self.mape_in_sample * 100:.2f}%\n"
            f"  c_fixed   = {c['c_fixed'].mean:.6e} s\n"
            f"  c_kv      = {c['c_kv'].mean:.6e} s/token\n"
            f"  c_compute = {c['c_compute'].mean:.6e} s/token"
        )


def _solve_3x3(a: list[list[float]], b: list[float]) -> tuple[list[float], list[list[float]]]:
    """Solve ``a x = b`` and return ``(x, a_inverse)`` by cofactor expansion.

    Three parameters, so the closed form is shorter and more predictable than
    implementing pivoting -- and the inverse is needed anyway for standard errors.
    """
    m = a
    det = (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )
    if abs(det) < 1e-300:
        raise FitError(
            "normal-equation matrix is singular: the sweep did not vary kv_tokens and "
            "batched_tokens independently, so their coefficients are not separable. "
            "Vary context length at fixed batch AND batch at fixed context."
        )

    cof = [
        [
            (m[1][1] * m[2][2] - m[1][2] * m[2][1]),
            -(m[0][1] * m[2][2] - m[0][2] * m[2][1]),
            (m[0][1] * m[1][2] - m[0][2] * m[1][1]),
        ],
        [
            -(m[1][0] * m[2][2] - m[1][2] * m[2][0]),
            (m[0][0] * m[2][2] - m[0][2] * m[2][0]),
            -(m[0][0] * m[1][2] - m[0][2] * m[1][0]),
        ],
        [
            (m[1][0] * m[2][1] - m[1][1] * m[2][0]),
            -(m[0][0] * m[2][1] - m[0][1] * m[2][0]),
            (m[0][0] * m[1][1] - m[0][1] * m[1][0]),
        ],
    ]
    inv = [[cof[i][j] / det for j in range(3)] for i in range(3)]
    x = [sum(inv[i][j] * b[j] for j in range(3)) for i in range(3)]
    return x, inv


def screen_decode_fit(
    samples: Sequence[StepSample], model: ModelSpec, device: DeviceSpec
) -> tuple[list[StepSample], list[str]]:
    """Screen dense single-GPU bf16 training timings, preserving all raw rows.

    Assume one weight pass at peak bandwidth. Exempt the input embedding lookup
    and one full L2 cache of resident weights. Sparse routing and sharded models
    do not have this traffic pattern. Never select holdout data by response time.
    """
    embedding_bytes = 2 * model.vocab_size * model.hidden_size
    floor = (model.param_bytes - embedding_bytes - device.l2_bytes) / device.hbm_bandwidth_bytes_s
    kept, excluded = [], []
    for row in samples:
        if (
            not model.is_moe and row.tp_size == 1 and row.kind == "decode"
            and not row.holdout and row.median_s < floor
        ):
            excluded.append(
                f"batched={row.batched_tokens} kv={row.kv_tokens}: "
                f"{row.median_s * 1e3:.3f} ms below weight-read estimate {floor * 1e3:.3f} ms"
            )
        else:
            kept.append(row)
    return kept, excluded


def fit_linear_step_model(
    samples: Sequence[StepSample],
    *,
    device_name: str,
    clocks_locked: bool = True,
    label: str = "target",
) -> FitResult:
    """Fit the three roofline coefficients to measured step times.

    Coefficients come back tagged ``MEASURED``/``SELF_MEASURED`` with no citation keys,
    because there is no longer a paper standing between the number and the hardware.
    """
    rows = [s for s in samples if not s.holdout]
    if len(rows) < MIN_SAMPLES:
        raise FitError(
            f"need at least {MIN_SAMPLES} non-holdout samples to fit three parameters "
            f"with a usable interval, got {len(rows)}"
        )

    # Design matrix columns: [1, kv_tokens, batched_tokens].
    xs = [(1.0, float(s.kv_tokens), float(s.batched_tokens)) for s in rows]
    ys = [s.median_s for s in rows]

    def solve(weights: list[float]) -> tuple[list[float], list[list[float]]]:
        ata = [
            [sum(w * xi[i] * xi[j] for w, xi in zip(weights, xs, strict=True)) for j in range(3)]
            for i in range(3)
        ]
        atb = [
            sum(w * xi[i] * y for w, xi, y in zip(weights, xs, ys, strict=True))
            for i in range(3)
        ]
        return _solve_3x3(ata, atb)

    # Pass 1: ordinary least squares, purely to get fitted values to weight by.
    beta, _ = solve([1.0] * len(rows))

    # Pass 2: weighted least squares with w = 1/yhat^2.
    #
    # Step-time noise is multiplicative -- a percentage jitter, not a fixed number of
    # microseconds -- so absolute error scales with the step time itself. Across this
    # grid that is a ~16x spread in sigma between the smallest and largest operating
    # point. Plain OLS assumes one common variance, which makes the standard error on
    # c_kv (estimated mostly from the long-context, high-error points) far too small:
    # measured empirically at 28% coverage for a nominal 90% interval. Weighting by the
    # fitted value restores both efficiency and honest intervals.
    #
    # Weights use fitted rather than measured values so that a point which happened to
    # come in low is not rewarded with extra influence.
    fitted = [max(beta[0] + beta[1] * xi[1] + beta[2] * xi[2], 1e-12) for xi in xs]
    weights = [1.0 / (f * f) for f in fitted]
    beta, inv = solve(weights)

    preds = [beta[0] + beta[1] * xi[1] + beta[2] * xi[2] for xi in xs]
    resid = [y - p for y, p in zip(ys, preds, strict=True)]
    dof = len(rows) - 3
    # Weighted residual variance: the scale factor on (X'WX)^-1. Dimensionless here,
    # because the weights carry the units.
    resid_var = (
        sum(w * r * r for w, r in zip(weights, resid, strict=True)) / dof if dof > 0 else 0.0
    )
    resid_std = math.sqrt(sum(r * r for r in resid) / dof) if dof > 0 else 0.0

    y_mean = sum(ys) / len(ys)
    ss_tot = sum((y - y_mean) ** 2 for y in ys)
    ss_res = sum(r * r for r in resid)
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    mape = sum(abs(r / y) for r, y in zip(resid, ys, strict=True) if y > 0) / len(ys)
    rels = [r / y for r, y in zip(resid, ys, strict=True) if y > 0]
    rel_std = statistics.pstdev(rels) if len(rels) > 1 else 0.0

    widen = 1.0 if clocks_locked else UNLOCKED_CLOCK_CI_WIDENING

    def coeff(i: int) -> Estimate:
        # Standard error from the residual variance and the (X'X)^-1 diagonal. A negative
        # diagonal entry would mean the solve went wrong, so guard rather than take
        # sqrt of it.
        var = resid_var * inv[i][i]
        se = math.sqrt(var) if var > 0 else 0.0
        half = CI_Z_90 * se * widen
        mean = beta[i]
        return Estimate(
            mean=mean,
            lo=mean - half,
            hi=mean + half,
            fidelity=Fidelity.MEASURED,
            provenance=Provenance.SELF_MEASURED,
            sources=(f"self:{device_name}",),
        )

    return FitResult(
        model=LinearStepModel(
            c_fixed=coeff(0), c_kv=coeff(1), c_compute=coeff(2), label=label
        ),
        n_samples=len(rows),
        r_squared=r_squared,
        residual_std_s=resid_std,
        residual_rel_std=rel_std,
        mape_in_sample=mape,
    )


@dataclass(frozen=True)
class HoldoutResult:
    """Out-of-sample error. This is the number that converts a 'not claimed' row."""

    n_samples: int
    mape: float
    worst_abs_pct: float
    worst_point: tuple[int, int]
    """``(batched_tokens, kv_tokens)`` of the worst-predicted point."""
    coverage: float
    """Fraction of held-out points whose measured time fell inside the model's interval."""

    def meets(self, target_mape: float) -> bool:
        return self.mape <= target_mape

    def summary(self, target_mape: float | None = None) -> str:
        verdict = ""
        if target_mape is not None:
            verdict = "  PASS" if self.meets(target_mape) else "  FAIL"
            verdict += f" (target {target_mape * 100:.0f}%)"
        return (
            f"held out n={self.n_samples}  MAPE={self.mape * 100:.2f}%  "
            f"worst={self.worst_abs_pct * 100:.2f}% at "
            f"batched={self.worst_point[0]} kv={self.worst_point[1]}  "
            f"interval coverage={self.coverage * 100:.0f}%{verdict}"
        )


def evaluate_holdout(fit: FitResult, holdout: Sequence[StepSample]) -> HoldoutResult:
    """Score a fitted model against points it never saw.

    In-sample MAPE measures how flexible three parameters are. This measures whether the
    roofline decomposition is the right *shape*, which is the only version of the claim
    VALIDATION.md is allowed to make.

    Takes the whole :class:`FitResult` rather than just the model because coverage needs
    the residual scale as well as the coefficients -- see below.
    """
    if not holdout:
        raise FitError("no holdout samples supplied")

    errs: list[float] = []
    inside = 0
    worst = 0.0
    worst_point = (0, 0)
    for s in holdout:
        est = fit.model.forward_time(s.batched_tokens, s.kv_tokens)
        err = abs(est.mean - s.median_s) / s.median_s
        errs.append(err)
        # Coverage is asked of a *new observation*, so the interval must be a prediction
        # interval, not a confidence interval for the mean response. forward_time
        # propagates coefficient uncertainty only; a fresh measurement also carries its
        # own scatter, and the two add in quadrature. Omitting the residual term made a
        # well-fitted model report 11% coverage for a nominal 90% interval -- the fit was
        # so good that the mean-response band collapsed below the noise it was being
        # judged against. Relative, because the noise is multiplicative (D-013).
        half_mean = max(est.hi - est.mean, est.mean - est.lo)
        half_resid = CI_Z_90 * fit.residual_rel_std * est.mean
        half = math.hypot(half_mean, half_resid)
        if est.mean - half <= s.median_s <= est.mean + half:
            inside += 1
        if err > worst:
            worst = err
            worst_point = (s.batched_tokens, s.kv_tokens)

    return HoldoutResult(
        n_samples=len(holdout),
        mape=sum(errs) / len(errs),
        worst_abs_pct=worst,
        worst_point=worst_point,
        coverage=inside / len(holdout),
    )


@dataclass(frozen=True)
class EfficiencyComparison:
    """Measured achieved-fraction-of-peak against the literature-calibrated constant.

    The headline of a self-measurement run: not "here are three numbers" but "here is how
    far the published fit we have been trusting sits from our own hardware."
    """

    name: str
    literature: float
    measured: float

    @property
    def relative_delta(self) -> float:
        return (self.measured - self.literature) / self.literature

    def line(self) -> str:
        return (
            f"  {self.name:32} literature {self.literature:.3f}  "
            f"measured {self.measured:.3f}  ({self.relative_delta * 100:+.1f}%)"
        )


def back_out_efficiencies(
    fit: FitResult,
    *,
    derived_c_fixed: float,
    derived_c_kv: float,
    derived_c_compute: float,
) -> list[EfficiencyComparison]:
    """Invert the fit into achieved-fraction-of-peak factors.

    Each coefficient is ``derived_at_100_percent_efficiency / efficiency``, so the
    efficiency implied by a measurement is ``derived / measured``. Pass the derived
    values from :mod:`specsim.cost.analytic` computed with the efficiency factors set to
    1.0.
    """
    from specsim.constants import (
        HBM_KV_READ_EFFICIENCY,
        HBM_WEIGHT_READ_EFFICIENCY,
        TENSOR_CORE_EFFICIENCY,
    )

    out: list[EfficiencyComparison] = []
    for name, lit, derived, measured in (
        ("HBM_WEIGHT_READ_EFFICIENCY", HBM_WEIGHT_READ_EFFICIENCY,
         derived_c_fixed, fit.model.c_fixed.mean),
        ("HBM_KV_READ_EFFICIENCY", HBM_KV_READ_EFFICIENCY,
         derived_c_kv, fit.model.c_kv.mean),
        ("TENSOR_CORE_EFFICIENCY", TENSOR_CORE_EFFICIENCY,
         derived_c_compute, fit.model.c_compute.mean),
    ):
        if measured <= 0:
            continue
        efficiency = derived / measured
        if efficiency > 1.0:
            # Nothing achieves more than peak. An efficiency above 1 means the fitted
            # coefficient is not measuring the thing this constant describes, and
            # reporting it would put an impossible number into VALIDATION.md.
            #
            # The real case that produced this: c_compute fitted on decode-only points
            # implied 471 TFLOPS on a 181 TFLOPS card. At decode the step is
            # memory-bound, so GEMM time hides behind the weight read; the additive
            # roofline's c_compute is then an *effective marginal* cost per token, not
            # the FLOPs-derived tensor-core term. Prefill points, where compute genuinely
            # dominates, gave 172 TFLOPS -- 95% of dense peak (D-019).
            raise FitError(
                f"{name} backs out to {efficiency:.2f}, above 1.0, which is physically "
                f"impossible: derived {derived:.4e} vs measured {measured:.4e}. Either "
                f"the device's peak in hw/devices is wrong (check dense vs with-sparsity) "
                f"or this coefficient does not measure what the constant describes -- "
                f"c_compute fitted on memory-bound decode points does not."
            )
        out.append(EfficiencyComparison(name=name, literature=lit, measured=efficiency))
    return out
