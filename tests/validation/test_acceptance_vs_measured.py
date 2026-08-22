"""Validate the acceptance model against SpecDecode-Bench's measured H100 traces.

This is the part of specsim that is checked against real measurement rather than against
a datasheet or a formula -- roughly 900,000 verification rounds of production vLLM on
H100, published by SpecDecode-Bench (CITATIONS.md).

Marked ``network`` because the traces are fetched at run time and never vendored.
"""

from __future__ import annotations

from typing import Any

import pytest

from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.validate.traces import TraceStats

pytestmark = pytest.mark.network


def _case_ids(cases: list[dict[str, Any]]) -> list[str]:
    return [f"{c['dataset']}-{c['proposer']}" for c in cases]


class TestMeanAcceptedLength:
    """The sharp check: model output must equal the measured mean, not approximate it.

    ``expected_tokens(k)`` telescopes to the empirical mean of ``acc_len`` once ``k``
    covers the longest observed run (see validate/traces.py). So this is an exact
    identity, and any deviation is an implementation bug rather than modelling error.
    Tolerance is 1e-9, not a percentage.
    """

    def test_all_cases(
        self, golden: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        spec = golden["mean_accepted_length"]
        tol = spec["tolerance_rel"]
        failures = []
        for case in spec["cases"]:
            stats = traces[case["dataset"], case["proposer"]]
            profile = stats.to_profile()
            predicted = profile.expected_tokens(profile.max_k).mean

            if stats.num_rounds != case["rounds"]:
                failures.append(
                    f"{case['dataset']}/{case['proposer']}: round count changed "
                    f"({stats.num_rounds} vs golden {case['rounds']}) -- upstream data moved"
                )
                continue
            if abs(predicted - stats.mean_accepted_length) > tol * stats.mean_accepted_length:
                failures.append(
                    f"{case['dataset']}/{case['proposer']}: model {predicted:.9f} != "
                    f"measured {stats.mean_accepted_length:.9f}"
                )
            if abs(stats.mean_accepted_length - case["expected"]) > 1e-5:
                failures.append(
                    f"{case['dataset']}/{case['proposer']}: measured "
                    f"{stats.mean_accepted_length:.6f} != golden {case['expected']}"
                )
        assert not failures, "\n".join(failures)


class TestFirstPositionAcceptance:
    def test_matches_golden(
        self, golden: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        spec = golden["alpha_first_position"]
        tol = spec["tolerance_abs"]
        for case in spec["cases"]:
            stats = traces[case["dataset"], case["proposer"]]
            alpha1 = stats.to_profile().alpha[0]
            assert alpha1 == pytest.approx(case["expected"], abs=tol), (
                f"{case['dataset']}/{case['proposer']}: alpha_1={alpha1:.4f}"
            )

    def test_eagle_alpha1_is_stable_across_domains(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """EAGLE's first-position acceptance barely moves: 0.693-0.717 over four domains.

        A learned draft head generalises; this is why a single EAGLE profile transfers
        across workloads reasonably well.
        """
        alphas = [
            traces[d, "eagle"].to_profile().alpha[0]
            for d in ("gsm8k", "sharegpt", "cnn", "instructcoder")
        ]
        assert max(alphas) - min(alphas) < 0.03

    def test_ngram_alpha1_is_wildly_domain_dependent(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """n-gram's first-position acceptance spans 0.157 to 0.649 -- a 4x range.

        n-gram acceptance is a property of how repetitive the *text* is, not of a trained
        model, so a profile measured on one domain says almost nothing about another.
        specsim must never transfer an n-gram profile across domains, and the 4x spread
        here is why.
        """
        alphas = {
            d: traces[d, "ngram"].to_profile().alpha[0]
            for d in ("gsm8k", "sharegpt", "cnn", "instructcoder")
        }
        assert max(alphas.values()) / min(alphas.values()) > 3.0
        assert alphas["instructcoder"] > alphas["gsm8k"]


class TestGeometricModelError:
    """The spec's premise, tested. See VALIDATION.md V-001."""

    def test_signed_errors_match_golden(
        self, golden: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        spec = golden["geometric_model_signed_error"]
        tol = spec["tolerance_abs"]
        for case in spec["cases"]:
            stats = traces[case["dataset"], case["proposer"]]
            profile = stats.to_profile()
            err = profile.geometric_overshoot(profile.max_k)
            assert err == pytest.approx(case["expected"], abs=tol), (
                f"{case['dataset']}/{case['proposer']}: signed error {err:+.3f}"
            )

    def test_geometric_is_not_systematically_optimistic(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """The spec claims the constant-alpha model systematically overestimates.

        It does not. Across eight measured (domain, proposer) pairs the error takes both
        signs, and the largest magnitudes are *under*-estimates.
        """
        errors = []
        for (_dataset, _proposer), stats in traces.items():
            profile = stats.to_profile()
            errors.append(profile.geometric_overshoot(profile.max_k))
        assert max(errors) > 0, "expected at least one over-estimate"
        assert min(errors) < 0, "expected at least one under-estimate"
        assert abs(min(errors)) > abs(max(errors)), (
            "the largest errors should be under-estimates, not over-estimates"
        )

    def test_ngram_is_badly_underestimated_by_constant_alpha(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """Every n-gram domain is under-estimated, by 19% to 71%.

        Mechanism: n-gram acceptance is bimodal. alpha_1 is low because the match usually
        fails outright, but *conditional* on the first token landing, later positions
        accept at 0.6-0.96 -- an n-gram hit means a genuine copy run from context. A
        constant-alpha model anchored at alpha_1 therefore understates n-gram badly.

        The practical consequence: a tool assuming "geometric overestimates, so I am
        being conservative" would turn n-gram OFF when it should be ON, and would be most
        wrong on code editing, where n-gram is strongest (measured accepted length 9.65).
        """
        for dataset in ("gsm8k", "sharegpt", "cnn", "instructcoder"):
            profile = traces[dataset, "ngram"].to_profile()
            err = profile.geometric_overshoot(profile.max_k)
            assert err < -0.15, f"{dataset}: expected large under-estimate, got {err:+.3f}"

    def test_ngram_conditional_acceptance_rises_after_first_position(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """The bimodality, stated directly as a property of the alphas."""
        for dataset in ("gsm8k", "sharegpt", "cnn"):
            alpha = traces[dataset, "ngram"].to_profile().alpha
            assert alpha[1] > alpha[0] * 1.5, f"{dataset}: alpha={alpha[:3]}"


class TestPublishedPoints:
    def test_eagle3_expected_tokens(self, golden: dict[str, Any]) -> None:
        case = golden["published_points"]["eagle3_cumulative_k3"]
        profile = AcceptanceProfile.from_cumulative(
            tuple(case["cumulative"]),
            proposer="eagle3",
            target_model="meta-llama/Llama-3.1-8B-Instruct",
            domain="mt-bench",
            sources=("eagle3-per-position",),
        )
        assert profile.expected_tokens(3).mean == pytest.approx(
            case["expected_tokens"], abs=case["tolerance_abs"]
        )

    def test_domain_spread_constant_is_justified(
        self, golden: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """DEFAULT_DOMAIN_SPREAD_REL must cover the observed cross-domain EAGLE spread."""
        from specsim.constants import DEFAULT_DOMAIN_SPREAD_REL

        means = [
            traces[d, "eagle"].mean_accepted_length
            for d in ("gsm8k", "sharegpt", "cnn", "instructcoder")
        ]
        centre = sum(means) / len(means)
        observed_rel = max(abs(m - centre) for m in means) / centre
        assert observed_rel < DEFAULT_DOMAIN_SPREAD_REL, (
            f"observed cross-domain spread {observed_rel:.3f} exceeds the "
            f"{DEFAULT_DOMAIN_SPREAD_REL} default -- widen the constant"
        )
