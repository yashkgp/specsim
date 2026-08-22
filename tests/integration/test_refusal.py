"""Refusal is a feature. These tests assert specsim declines rather than guesses.

The spec's third principle -- never silently extrapolate to unmeasured hardware -- is only
real if it is enforced. Each of these has a failure mode where specsim would produce a
plausible-looking number with no basis, which is worse than an error.
"""

from __future__ import annotations

import pytest

from specsim.cost.analytic import CALIBRATED_DEVICE
from specsim.hw.device import UnknownDeviceError, load_device, peak_flops_for
from specsim.model.spec import (
    UnknownModelError,
    UnsupportedArchitectureError,
    load_model,
)
from specsim.report.advise import RefusedError, advise
from specsim.report.emit import UnknownFlagError, check_flag
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.types import SLO, DeployConfig

SHAPES = [(512, 256)] * 40


def profile() -> AcceptanceProfile:
    return AcceptanceProfile.from_cumulative(
        (0.75, 0.55, 0.41),
        proposer="eagle3",
        target_model="meta-llama/Llama-3.1-8B-Instruct",
        domain="mt-bench",
        sources=("eagle3-per-position",),
    )


class TestUncalibratedHardware:
    @pytest.mark.parametrize("device", ["a100_80g_sxm", "h200_sxm", "l40s", "rtx4090"])
    def test_refuses_by_default(self, device: str) -> None:
        with pytest.raises(RefusedError, match="no calibrated operator model"):
            advise(
                load_model("meta-llama/Llama-3.1-8B-Instruct"),
                load_device(device),
                gpus=1, qps=4.0, slo=SLO(tpot_ms_p90=50.0),
                profile=profile(), request_shapes=SHAPES,
            )

    def test_allow_analytic_proceeds_but_stamps_low_confidence(self) -> None:
        """The escape hatch must be explicit and must taint the output."""
        advice = advise(
            load_model("meta-llama/Llama-3.1-8B-Instruct"),
            load_device("h200_sxm"),
            gpus=1, qps=4.0, slo=SLO(tpot_ms_p90=100.0),
            profile=profile(), request_shapes=SHAPES,
            allow_analytic=True,
        )
        assert advice.low_confidence
        assert "LOW CONFIDENCE" in advice.render()
        assert any("no calibrated operator model" in w for w in advice.warnings)

    def test_calibrated_device_is_not_low_confidence(self) -> None:
        advice = advise(
            load_model("meta-llama/Llama-3.1-8B-Instruct"),
            load_device(CALIBRATED_DEVICE),
            gpus=1, qps=4.0, slo=SLO(tpot_ms_p90=100.0),
            profile=profile(), request_shapes=SHAPES,
        )
        assert not advice.low_confidence
        assert "LOW CONFIDENCE" not in advice.render()


class TestMissingAcceptanceData:
    def test_refuses_speculation_without_a_measured_profile(self) -> None:
        """Acceptance is measured, never synthesised. Guessing it would fake the answer."""
        with pytest.raises(RefusedError, match="no acceptance profile"):
            advise(
                load_model("meta-llama/Llama-3.1-8B-Instruct"),
                load_device(CALIBRATED_DEVICE),
                gpus=1, qps=4.0, slo=SLO(tpot_ms_p90=50.0),
                profile=None, request_shapes=SHAPES,
                proposers=("off", "eagle3"),
            )

    def test_searching_without_speculation_needs_no_profile(self) -> None:
        advice = advise(
            load_model("meta-llama/Llama-3.1-8B-Instruct"),
            load_device(CALIBRATED_DEVICE),
            gpus=1, qps=4.0, slo=SLO(tpot_ms_p90=100.0),
            profile=None, request_shapes=SHAPES, proposers=("off",),
        )
        assert advice.top.cfg.proposer == "off"
        assert advice.table == []

    def test_refuses_k_beyond_measured_positions(self) -> None:
        with pytest.raises(ValueError, match="does not extrapolate acceptance"):
            profile().expected_tokens(4)


class TestUnreachableTargets:
    def test_refuses_an_impossible_slo(self) -> None:
        with pytest.raises(RefusedError, match=r"no config meets the SLO|survives pruning"):
            advise(
                load_model("meta-llama/Llama-3.3-70B-Instruct"),
                load_device(CALIBRATED_DEVICE),
                gpus=8, qps=200.0, slo=SLO(tpot_ms_p90=0.5),
                profile=profile(), request_shapes=SHAPES,
            )

    def test_refuses_a_model_that_cannot_fit(self) -> None:
        with pytest.raises(RefusedError, match=r"survives pruning|meets the SLO"):
            advise(
                load_model("meta-llama/Llama-3.3-70B-Instruct"),
                load_device("rtx4090"),
                gpus=1, qps=1.0, slo=SLO(tpot_ms_p90=1000.0),
                profile=profile(), request_shapes=SHAPES,
                allow_analytic=True,
            )


class TestUnknownInputs:
    def test_unknown_device_lists_alternatives(self) -> None:
        with pytest.raises(UnknownDeviceError, match="Available:"):
            load_device("gb200_nvl72")

    def test_unknown_model_lists_bundled(self) -> None:
        with pytest.raises(UnknownModelError, match="Bundled:"):
            load_model("acme/NotARealModel")

    def test_unsupported_architecture_is_not_silently_parsed_as_llama(
        self, tmp_path: object
    ) -> None:
        """Guessing at an unknown attention layout is how KV estimates go 85x wrong."""
        import json
        from pathlib import Path

        assert isinstance(tmp_path, Path)
        path = tmp_path / "config.json"
        path.write_text(json.dumps({"model_type": "some_new_ssm", "hidden_size": 4096}))
        with pytest.raises(UnsupportedArchitectureError, match="will not guess"):
            load_model(str(path))

    def test_fp8_on_hardware_without_fp8_tensor_cores(self) -> None:
        with pytest.raises(ValueError, match="no fp8 tensor-core path"):
            peak_flops_for(load_device("a100_80g_sxm"), "fp8")

    def test_unknown_vllm_flag_is_never_emitted(self) -> None:
        with pytest.raises(UnknownFlagError, match="not a vLLM"):
            check_flag("--invent-a-flag")


class TestConfigValidation:
    def test_speculation_without_k_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="requires num_speculative_tokens >= 1"):
            DeployConfig(
                tp_size=1, max_num_seqs=8, max_num_batched_tokens=512, dtype="bf16",
                kv_dtype="bf16", gpu_memory_utilization=0.9, enable_prefix_caching=True,
                proposer="eagle3", num_speculative_tokens=0,
            )

    def test_k_without_speculation_is_rejected(self) -> None:
        with pytest.raises(ValueError, match="must be 0 when proposer='off'"):
            DeployConfig(
                tp_size=1, max_num_seqs=8, max_num_batched_tokens=512, dtype="bf16",
                kv_dtype="bf16", gpu_memory_utilization=0.9, enable_prefix_caching=True,
                proposer="off", num_speculative_tokens=3,
            )

    def test_draft_proposer_requires_a_draft_model(self) -> None:
        with pytest.raises(ValueError, match="requires draft_model"):
            DeployConfig(
                tp_size=1, max_num_seqs=8, max_num_batched_tokens=512, dtype="bf16",
                kv_dtype="bf16", gpu_memory_utilization=0.9, enable_prefix_caching=True,
                proposer="draft", num_speculative_tokens=3,
            )

    def test_mla_without_kv_lora_rank_is_rejected(self) -> None:
        """Falling back to num_kv_heads * head_dim would be wrong by ~85x."""
        from specsim.types import ModelSpec

        with pytest.raises(ValueError, match="requires kv_lora_rank"):
            ModelSpec(
                hf_id="fake/mla", num_layers=4, hidden_size=512, intermediate_size=1024,
                num_attn_heads=8, num_kv_heads=8, head_dim=64, vocab_size=1000,
                is_moe=False, num_experts=None, experts_per_token=None,
                attn_kind="mla", param_bytes=1000,
            )
