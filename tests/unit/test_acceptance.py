"""Acceptance-profile math, checked against published numbers by hand.

The headline check is that E[tokens](3) reproduces EAGLE-3's published cumulative
acceptance rates exactly. That number is the foundation of every speedup specsim
predicts, so it is worked by hand here rather than trusted to the implementation.
"""

from __future__ import annotations

import itertools

import pytest
from hypothesis import given
from hypothesis import strategies as st

from specsim.spec_decode.acceptance import (
    AcceptanceProfile,
    CIMethod,
    geometric_bound_holds,
    wilson_interval,
)

EAGLE3_CUMULATIVE = (0.75, 0.55, 0.41)
"""Published per-position cumulative acceptance at k=3. See CITATIONS.md eagle3-per-position."""


def eagle3() -> AcceptanceProfile:
    return AcceptanceProfile.from_cumulative(
        EAGLE3_CUMULATIVE,
        proposer="eagle3",
        target_model="meta-llama/Llama-3.1-8B-Instruct",
        domain="mt-bench",
        sources=("eagle3-per-position",),
    )


class TestEagle3PublishedNumbers:
    def test_expected_tokens_matches_hand_calculation(self) -> None:
        """E[tokens](3) = 1 + 0.75 + 0.55 + 0.41 = 2.71, exactly."""
        assert eagle3().expected_tokens(3).mean == pytest.approx(2.71, abs=1e-9)

    def test_cumulative_round_trips(self) -> None:
        """Conditional alphas must reproduce the published cumulative rates."""
        assert eagle3().cumulative(3) == pytest.approx(list(EAGLE3_CUMULATIVE))

    def test_conditional_alphas_are_nearly_flat(self) -> None:
        """The finding behind VALIDATION.md V-002.

        EAGLE-3's *cumulative* rates decay steeply (.75 -> .41), which is what invites
        the assumption that per-position acceptance is decaying. But the *conditional*
        alphas are .750/.733/.745 -- essentially flat. The constant-alpha model is
        therefore nearly right for EAGLE-3, which is the opposite of what the spec's
        example output assumes.
        """
        alpha = eagle3().alpha
        assert alpha == pytest.approx((0.75, 0.55 / 0.75, 0.41 / 0.55))
        assert max(alpha) - min(alpha) < 0.02

    def test_geometric_overshoot_is_small_for_eagle3(self) -> None:
        """Under 1%, not the double digits a decaying-alpha story would predict."""
        assert eagle3().geometric_overshoot(3) == pytest.approx(0.009, abs=0.002)

    def test_partial_k_sums_prefixes(self) -> None:
        p = eagle3()
        assert p.expected_tokens(0).mean == pytest.approx(1.0)
        assert p.expected_tokens(1).mean == pytest.approx(1.75)
        assert p.expected_tokens(2).mean == pytest.approx(2.30)


class TestGeometricOvershoot:
    def test_decaying_alpha_makes_geometric_optimistic(self) -> None:
        """Where the naive assumption actually bites: n-gram-like sharp decay."""
        p = AcceptanceProfile(
            alpha=(0.60, 0.25, 0.10),
            proposer="ngram",
            target_model="m",
            domain="sharegpt",
            temperature=0.0,
            sources=("test",),
        )
        assert p.geometric_overshoot(3) > 0.20
        assert geometric_bound_holds(p, 3)

    def test_bound_can_fail_when_alpha_increases(self) -> None:
        """Reported, not asserted away -- rising acceptance is real on structured text."""
        p = AcceptanceProfile(
            alpha=(0.40, 0.80, 0.90),
            proposer="custom",
            target_model="m",
            domain="code",
            temperature=0.0,
            sources=("test",),
        )
        assert not geometric_bound_holds(p, 3)
        assert p.geometric_overshoot(3) < 0


class TestConstruction:
    def test_rejects_increasing_cumulative(self) -> None:
        """Guards the most likely misuse: passing conditional alphas as cumulative."""
        with pytest.raises(ValueError, match="non-increasing"):
            AcceptanceProfile.from_cumulative(
                (0.75, 0.80), proposer="p", target_model="m", domain="d",
                sources=("s",),
            )

    def test_from_counts_gives_wilson_intervals(self) -> None:
        p = AcceptanceProfile.from_counts(
            attempts=(1000, 750, 550),
            accepts=(750, 550, 410),
            proposer="eagle3", target_model="m", domain="gsm8k", sources=("s",),
        )
        assert p.ci_method is CIMethod.WILSON
        assert p.alpha[0] == pytest.approx(0.75)
        # Counts recover the same cumulative curve the published rates describe.
        assert p.cumulative(3) == pytest.approx([0.75, 0.55, 0.41], abs=1e-3)

    def test_from_counts_truncates_at_unreached_position(self) -> None:
        p = AcceptanceProfile.from_counts(
            attempts=(100, 50, 0), accepts=(50, 25, 0),
            proposer="p", target_model="m", domain="d", sources=("s",),
        )
        assert p.max_k == 2

    def test_requires_citation(self) -> None:
        with pytest.raises(ValueError, match="cite where its numbers came from"):
            AcceptanceProfile(alpha=(0.5,), proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=())

    def test_wilson_requires_matching_sample_counts(self) -> None:
        with pytest.raises(ValueError, match="n_samples has"):
            AcceptanceProfile(alpha=(0.5, 0.4), proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=("s",),
                              ci_method=CIMethod.WILSON, n_samples=(10,))


class TestRefusalToExtrapolate:
    def test_k_beyond_measured_positions_refused(self) -> None:
        """Acceptance decay past the measured horizon is exactly what we will not guess."""
        with pytest.raises(ValueError, match="does not extrapolate acceptance"):
            eagle3().expected_tokens(4)

    def test_negative_k_refused(self) -> None:
        with pytest.raises(ValueError, match="non-negative"):
            eagle3().expected_tokens(-1)


class TestWilson:
    def test_interval_stays_in_unit_range_at_boundary(self) -> None:
        """The reason we use Wilson rather than Wald: p=1.0 must not give hi > 1."""
        _, lo, hi = wilson_interval(50, 50)
        assert 0.0 <= lo <= 1.0
        assert hi <= 1.0

    def test_more_samples_narrow_the_interval(self) -> None:
        _, lo_small, hi_small = wilson_interval(75, 100)
        _, lo_big, hi_big = wilson_interval(7500, 10000)
        assert (hi_big - lo_big) < (hi_small - lo_small)

    def test_point_estimate_is_the_raw_proportion(self) -> None:
        p, _, _ = wilson_interval(3, 4)
        assert p == pytest.approx(0.75)

    def test_validates_inputs(self) -> None:
        with pytest.raises(ValueError, match="n must be positive"):
            wilson_interval(1, 0)
        with pytest.raises(ValueError, match="successes must be in"):
            wilson_interval(5, 4)


class TestProperties:
    @given(st.lists(st.floats(0.01, 0.99), min_size=1, max_size=8))
    def test_expected_tokens_non_decreasing_in_k(self, alphas: list[float]) -> None:
        p = AcceptanceProfile(alpha=tuple(alphas), proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=("s",))
        vals = [p.expected_tokens(k).mean for k in range(len(alphas) + 1)]
        assert all(b >= a - 1e-12 for a, b in itertools.pairwise(vals))

    @given(st.lists(st.floats(0.01, 0.99), min_size=1, max_size=8))
    def test_expected_tokens_at_least_one(self, alphas: list[float]) -> None:
        """The bonus token is unconditional, so E[tokens] can never fall below 1."""
        p = AcceptanceProfile(alpha=tuple(alphas), proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=("s",))
        assert p.expected_tokens(len(alphas)).mean >= 1.0

    @given(st.lists(st.floats(0.05, 0.95), min_size=2, max_size=6))
    def test_geometric_bound_holds_when_alpha_non_increasing(
        self, alphas: list[float]
    ) -> None:
        """The spec's stated property, tested on the precondition that makes it true."""
        monotone = tuple(sorted(alphas, reverse=True))
        p = AcceptanceProfile(alpha=monotone, proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=("s",))
        assert geometric_bound_holds(p, len(monotone))

    @given(st.lists(st.floats(0.05, 0.95), min_size=1, max_size=6))
    def test_interval_contains_mean(self, alphas: list[float]) -> None:
        p = AcceptanceProfile(alpha=tuple(alphas), proposer="p", target_model="m",
                              domain="d", temperature=0.0, sources=("s",))
        e = p.expected_tokens(len(alphas))
        assert e.lo <= e.mean <= e.hi
