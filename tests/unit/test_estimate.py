"""Estimate arithmetic and the invariants that keep output honest."""

from __future__ import annotations

import math

import pytest
from hypothesis import given
from hypothesis import strategies as st

from specsim.types import Estimate, Fidelity, Provenance, sum_estimates


def mk(mean: float, rel: float = 0.1, **kw: object) -> Estimate:
    return Estimate.from_rel(
        mean,
        rel,
        kw.pop("fidelity", Fidelity.INTERPOLATED),  # type: ignore[arg-type]
        kw.pop("provenance", Provenance.THIRD_PARTY),  # type: ignore[arg-type]
        sources=kw.pop("sources", ("test",)),  # type: ignore[arg-type]
    )


class TestConstruction:
    def test_bounds_are_validated(self) -> None:
        with pytest.raises(ValueError, match="lo <= mean <= hi"):
            Estimate(mean=1.0, lo=2.0, hi=3.0, fidelity=Fidelity.MEASURED,
                     provenance=Provenance.DERIVED)

    def test_third_party_must_cite(self) -> None:
        """The whole provenance scheme is worthless if a citation can be omitted."""
        with pytest.raises(ValueError, match="must carry at least one citation"):
            Estimate(mean=1.0, lo=0.9, hi=1.1, fidelity=Fidelity.MEASURED,
                     provenance=Provenance.THIRD_PARTY, sources=())

    def test_exact_has_zero_width(self) -> None:
        e = Estimate.exact(5.0)
        assert e.rel_width == 0.0
        assert e.format("ms") == "5.0 ms"

    def test_from_mean_std_uses_90_percent_quantile(self) -> None:
        e = Estimate.from_mean_std(100.0, 10.0, Fidelity.MEASURED, Provenance.DERIVED)
        assert e.hi == pytest.approx(100.0 + 1.645 * 10.0)


class TestArithmetic:
    def test_sum_combines_half_widths_in_quadrature(self) -> None:
        # 1.0 and 1.0 -> sqrt(2), not 2.0. Adding linearly would over-state the interval.
        s = mk(10.0, 0.1) + mk(10.0, 0.1)
        assert s.mean == pytest.approx(20.0)
        assert s.hi_half_width == pytest.approx(math.sqrt(2.0))

    def test_sum_takes_worst_fidelity_and_provenance(self) -> None:
        good = mk(1.0, fidelity=Fidelity.MEASURED, provenance=Provenance.THIRD_PARTY)
        bad = mk(1.0, fidelity=Fidelity.ANALYTIC, provenance=Provenance.VENDOR_SPEC)
        s = good + bad
        assert s.fidelity is Fidelity.ANALYTIC
        assert s.provenance is Provenance.VENDOR_SPEC
        assert not s.is_trustworthy

    def test_sum_merges_citations_without_duplicates(self) -> None:
        a = mk(1.0, sources=("x", "y"))
        b = mk(1.0, sources=("y", "z"))
        assert (a + b).sources == ("x", "y", "z")

    def test_scalar_multiply_scales_width_linearly(self) -> None:
        """A known constant introduces no new uncertainty, so relative width is invariant."""
        e = mk(10.0, 0.1)
        assert (e * 3).rel_width == pytest.approx(e.rel_width)
        assert (e * 3).mean == pytest.approx(30.0)

    def test_division_combines_relative_widths(self) -> None:
        r = mk(10.0, 0.1) / mk(5.0, 0.2)
        assert r.mean == pytest.approx(2.0)
        assert r.rel_width / 2 == pytest.approx(math.sqrt(0.1**2 + 0.2**2), rel=1e-6)

    def test_division_crosses_asymmetric_bounds(self) -> None:
        """A larger denominator gives a smaller ratio, so its hi feeds the ratio's lo.

        Getting this backwards is invisible with symmetric intervals and wrong for every
        Wilson-derived quantity, which is most of the acceptance model.
        """
        num = Estimate(mean=10.0, lo=9.0, hi=11.0, fidelity=Fidelity.MEASURED,
                       provenance=Provenance.DERIVED)
        # Denominator skewed upward: hi is far, lo is near.
        den = Estimate(mean=2.0, lo=1.9, hi=3.0, fidelity=Fidelity.MEASURED,
                       provenance=Provenance.DERIVED)
        r = num / den
        assert r.lo_half_width > r.hi_half_width

    def test_divide_by_zero_refused(self) -> None:
        with pytest.raises(ZeroDivisionError):
            mk(1.0) / 0
        with pytest.raises(ZeroDivisionError):
            mk(1.0) / Estimate.exact(0.0)

    def test_sum_estimates_empty_is_exact_zero(self) -> None:
        z = sum_estimates([])
        assert z.mean == 0.0
        assert z.rel_width == 0.0


class TestTrustworthiness:
    @pytest.mark.parametrize(
        ("fid", "prov", "expected"),
        [
            (Fidelity.MEASURED, Provenance.SELF_MEASURED, True),
            (Fidelity.MEASURED, Provenance.THIRD_PARTY, True),
            (Fidelity.INTERPOLATED, Provenance.THIRD_PARTY, True),
            (Fidelity.EXTRAPOLATED, Provenance.THIRD_PARTY, False),
            # A roofline off datasheet peaks is a bound, never a prediction.
            (Fidelity.MEASURED, Provenance.VENDOR_SPEC, False),
            (Fidelity.ANALYTIC, Provenance.DERIVED, False),
        ],
    )
    def test_matrix(self, fid: Fidelity, prov: Provenance, expected: bool) -> None:
        src = ("test",) if prov is Provenance.THIRD_PARTY else ()
        e = Estimate(mean=1.0, lo=0.9, hi=1.1, fidelity=fid, provenance=prov, sources=src)
        assert e.is_trustworthy is expected


class TestFormatting:
    def test_asymmetric_interval_survives_to_output(self) -> None:
        e = Estimate(mean=10.0, lo=9.0, hi=12.0, fidelity=Fidelity.MEASURED,
                     provenance=Provenance.DERIVED)
        assert e.format("ms") == "10.0 +2.0/-1.0 ms"

    def test_near_symmetric_renders_compactly(self) -> None:
        assert mk(10.0, 0.1).format("ms") == "10.0 ± 1.0 ms"


class TestProperties:
    @given(
        st.floats(0.1, 1e6),
        st.floats(0.0, 0.5),
        st.floats(0.1, 1e6),
        st.floats(0.0, 0.5),
    )
    def test_sum_width_never_exceeds_linear_sum(
        self, m1: float, r1: float, m2: float, r2: float
    ) -> None:
        """Quadrature is always at most the linear sum. If this fails, D-002 is wrong."""
        a, b = mk(m1, r1), mk(m2, r2)
        s = a + b
        assert s.hi_half_width <= a.hi_half_width + b.hi_half_width + 1e-6

    @given(st.floats(0.1, 1e6), st.floats(0.0, 0.5), st.floats(0.1, 100.0))
    def test_scalar_multiply_preserves_relative_width(
        self, mean: float, rel: float, k: float
    ) -> None:
        e = mk(mean, rel)
        assert (e * k).rel_width == pytest.approx(e.rel_width, rel=1e-6)
