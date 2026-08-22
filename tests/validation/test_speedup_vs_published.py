"""Validate the cost and speedup model against published H100 measurements.

Two kinds of check here, and the difference matters:

* **Regression guards** on the roofline coefficients. specsim's efficiency factors were
  calibrated *from* those published coefficients, so agreement is tautological. These
  tests catch a broken derivation, not a wrong model, and are labelled as such.
* **Out-of-sample anchors**: published measured speedups specsim was never fitted to.
  These are the actual validation.
"""

from __future__ import annotations

import itertools
from typing import Any

import pytest

from specsim.constants import (
    HBM_KV_READ_EFFICIENCY,
    HBM_WEIGHT_READ_EFFICIENCY,
    TENSOR_CORE_EFFICIENCY,
)
from specsim.cost.analytic import target_step_model
from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.spec_decode.step_model import (
    find_crossover,
    optimal_k_curve,
    round_breakdown,
    speedup,
)
from specsim.types import DeployConfig
from specsim.validate.traces import TraceStats

pytestmark = pytest.mark.network


def cfg(**kw: object) -> DeployConfig:
    base: dict[str, object] = {
        "tp_size": 1, "max_num_seqs": 256, "max_num_batched_tokens": 8192,
        "dtype": "bf16", "kv_dtype": "bf16", "gpu_memory_utilization": 0.90,
        "enable_prefix_caching": True, "proposer": "eagle3",
        "num_speculative_tokens": 3,
    }
    base.update(kw)
    return DeployConfig(**base)  # type: ignore[arg-type]


class TestEfficiencyFactorsArePhysical:
    """Not a fit check -- a plausibility check on what the fit implied."""

    def test_all_below_unity(self) -> None:
        """An efficiency above 1.0 would mean beating datasheet peak. Impossible."""
        for name, value in [
            ("kv_read", HBM_KV_READ_EFFICIENCY),
            ("weight_read", HBM_WEIGHT_READ_EFFICIENCY),
            ("tensor_core", TENSOR_CORE_EFFICIENCY),
        ]:
            assert 0.0 < value <= 1.0, f"{name}={value} is not a physical efficiency"

    def test_kv_read_is_near_peak(self) -> None:
        """A coalesced streaming read should hit peak HBM, and the fit says it does.

        This is the load-bearing evidence that the three-term roofline decomposition is
        correct: one of its terms needed essentially no correction to match measurement.
        """
        assert HBM_KV_READ_EFFICIENCY > 0.98

    def test_compute_efficiency_is_a_plausible_mfu(self) -> None:
        assert 0.60 < TENSOR_CORE_EFFICIENCY < 0.90


class TestStepCoefficients:
    """REGRESSION GUARD, not validation -- see the module docstring."""

    def test_reproduces_published_fit_at_tp1(self, golden_speedup: dict[str, Any]) -> None:
        spec = golden_speedup["step_coefficients"]
        model = load_model(spec["model"])
        device = load_device(spec["device"])
        model_cfg = cfg(tp_size=spec["tp_size"], proposer="off", num_speculative_tokens=0)
        step = target_step_model(model, device, model_cfg)
        tol = spec["tolerance_rel"]
        published = spec["published"]

        assert step.c_fixed.mean == pytest.approx(published["c_fixed_s"], rel=tol)
        assert step.c_kv.mean == pytest.approx(published["c_kv_s_per_token"], rel=tol)
        assert step.c_compute.mean == pytest.approx(
            published["c_compute_s_per_token"], rel=tol
        )

    def test_coefficients_scale_with_tensor_parallelism(self) -> None:
        """Both the weight and compute terms shard; the KV term shards with KV heads."""
        model = load_model("meta-llama/Llama-3.1-8B-Instruct")
        device = load_device("h100_sxm")
        one = target_step_model(model, device, cfg(tp_size=1, proposer="off",
                                                  num_speculative_tokens=0))
        four = target_step_model(model, device, cfg(tp_size=4, proposer="off",
                                                   num_speculative_tokens=0))
        assert four.c_fixed.mean == pytest.approx(one.c_fixed.mean / 4, rel=0.01)
        assert four.c_compute.mean == pytest.approx(one.c_compute.mean / 4, rel=0.01)


class TestOutOfSampleAnchors:
    """The real validation: published speedups specsim was not calibrated against."""

    def test_anchors(
        self,
        golden_speedup: dict[str, Any],
        traces: dict[tuple[str, str], TraceStats],
    ) -> None:
        failures: list[str] = []
        for anchor in golden_speedup["speedup_anchors"]:
            model = load_model(anchor["model"])
            device = load_device(anchor["device"])
            src = anchor["acceptance_from"]
            profile = traces[src["dataset"], src["proposer"]].to_profile(
                target_model=anchor["model"]
            )
            predicted = speedup(
                model, device,
                cfg(tp_size=anchor["tp_size"], num_speculative_tokens=anchor["k"]),
                profile,
                batch_size=anchor["batch_size"],
                avg_kv_len=anchor["avg_kv_len"],
                k=anchor["k"],
            )
            published = anchor["published_speedup"]
            rel_err = abs(predicted.mean - published) / published
            if rel_err > anchor["tolerance_rel"]:
                failures.append(
                    f"{anchor['name']}: predicted {predicted.mean:.3f} vs published "
                    f"{published} ({rel_err * 100:+.1f}%, tolerance "
                    f"{anchor['tolerance_rel'] * 100:.0f}%)"
                )
            if anchor.get("must_be_in_ci") and not predicted.lo <= published <= predicted.hi:
                failures.append(
                    f"{anchor['name']}: published {published} outside predicted CI "
                    f"[{predicted.lo:.3f}, {predicted.hi:.3f}]"
                )
        assert not failures, "\n".join(failures)


class TestQualitativeFindings:
    """Published conclusions, encoded as properties the model must satisfy."""

    def _profile_and_model(self, traces: dict[tuple[str, str], TraceStats]) -> Any:
        return (
            load_model("meta-llama/Llama-3.1-8B-Instruct"),
            load_device("h100_sxm"),
            traces["gsm8k", "eagle"].to_profile(),
        )

    def test_verification_dominates_and_grows(
        self, golden_speedup: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """"Verification by the target model dominates the execution." """
        spec = golden_speedup["qualitative"]["verify_dominates"]
        model, device, profile = self._profile_and_model(traces)
        shares = [
            round_breakdown(
                model, device, cfg(), profile,
                batch_size=b, avg_kv_len=178, k=3,
            ).verify_share
            for b in (1, 8, 32, 128, 256)
        ]
        assert shares[0] > spec["min_share_at_batch_1"]
        if spec["must_increase_with_batch"]:
            assert all(b >= a - 1e-9 for a, b in itertools.pairwise(shares))

    def test_speedup_decays_monotonically_with_batch(
        self, golden_speedup: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        spec = golden_speedup["qualitative"]["speedup_decays_with_batch"]
        model, device, profile = self._profile_and_model(traces)
        values = [
            speedup(model, device, cfg(), profile, batch_size=b, avg_kv_len=178, k=3).mean
            for b in spec["batch_sizes"]
        ]
        assert all(b <= a + 1e-9 for a, b in itertools.pairwise(values)), values

    def test_no_net_negative_crossover_for_head_proposer_in_measured_range(
        self, golden_speedup: dict[str, Any], traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """Claiming one would contradict SpecDecode-Bench's measurement. See D-010."""
        spec = golden_speedup["qualitative"]["no_net_negative_for_head_proposers"]
        model, device, profile = self._profile_and_model(traces)
        limit = spec["max_batch_size"]
        batch_sizes = tuple(b for b in (1, 2, 4, 8, 16, 32, 64, 128) if b <= limit)
        result = find_crossover(
            model, device, cfg(), profile,
            batch_sizes=batch_sizes, avg_kv_len=178, k_max=8,
        )
        assert not result.has_net_negative_crossover, (
            f"specsim claims net-negative at B={result.batch_size}, but EAGLE is measured "
            f"net-positive through B={limit}"
        )
        for point in result.curve:
            assert point.speedup.mean > spec["adaptive_k_must_stay_above"]

    def test_optimal_k_is_non_increasing_in_batch_size(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """The property the emitted table monetises."""
        model, device, profile = self._profile_and_model(traces)
        curve = optimal_k_curve(model, device, cfg(), profile, avg_kv_len=178, k_max=8)
        ks = [p.best_k for p in curve]
        assert all(b <= a for a, b in itertools.pairwise(ks)), ks
        assert ks[0] > ks[-1], f"k never decayed: {ks}"

    def test_static_k_eventually_loses_to_adaptive_k(
        self, traces: dict[tuple[str, str], TraceStats]
    ) -> None:
        """The whole argument for num_speculative_tokens_per_batch_size.

        A k chosen for low load must eventually be beaten by adapting -- and on this data
        it does not merely lose, it goes actively harmful (below 1.0) while adaptive k is
        still winning. If this ever stops holding, the tool has no reason to exist.
        """
        model, device, profile = self._profile_and_model(traces)
        high_batch = 512
        static = speedup(
            model, device, cfg(), profile, batch_size=high_batch, avg_kv_len=178, k=3
        )
        curve = optimal_k_curve(
            model, device, cfg(), profile,
            batch_sizes=(high_batch,), avg_kv_len=178, k_max=8,
        )
        adaptive = curve[0].speedup
        assert adaptive.mean > static.mean
        assert static.mean < 1.0, (
            f"expected static k=3 to be actively harmful at B={high_batch}, "
            f"got {static.mean:.3f}"
        )
        assert adaptive.mean > 1.0
