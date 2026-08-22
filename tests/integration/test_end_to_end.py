"""End-to-end: search, emit, and the time budget.

The spec's hard requirement is that ``advise`` completes in under ten seconds on a laptop.
It is asserted here rather than measured by hand, because it is the constraint that shaped
the search architecture (see search/rank.py) and a regression in it would be silent.
"""

from __future__ import annotations

import itertools
import json

import pytest

from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.report.advise import advice_to_dict, advise
from specsim.report.emit import (
    dynamic_sd_table,
    flag_diff,
    parse_current_flags,
    serve_command,
    serve_flags,
    speculative_config,
    table_is_worth_emitting,
    vllm_schema,
)
from specsim.spec_decode.acceptance import AcceptanceProfile
from specsim.spec_decode.step_model import CurvePoint
from specsim.types import SLO, DeployConfig, Estimate

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SHAPES = [(94, 166)] * 60  # gsm8k-shaped: short prompts, short outputs


def profile() -> AcceptanceProfile:
    return AcceptanceProfile.from_cumulative(
        (0.75, 0.55, 0.41),
        proposer="eagle3", target_model=MODEL, domain="mt-bench",
        sources=("eagle3-per-position",),
    )


def point(batch_size: int, best_k: int) -> CurvePoint:
    return CurvePoint(
        batch_size=batch_size,
        best_k=best_k,
        speedup=Estimate.exact(1.5),
        verify_share=0.7,
    )


class TestAdviseEndToEnd:
    @pytest.fixture(scope="class")
    @classmethod
    def advice(cls) -> object:
        return advise(
            load_model(MODEL), load_device("h100_sxm"),
            gpus=4, qps=8.0, slo=SLO(ttft_ms_p90=300.0, tpot_ms_p90=15.0),
            profile=profile(), request_shapes=SHAPES,
        )

    def test_completes_within_the_ten_second_budget(self, advice: object) -> None:
        from specsim.report.advise import Advice

        assert isinstance(advice, Advice)
        assert advice.elapsed_s < 10.0, f"advise took {advice.elapsed_s:.1f}s"

    def test_every_reported_number_carries_an_interval_and_provenance(
        self, advice: object
    ) -> None:
        from specsim.report.advise import Advice

        assert isinstance(advice, Advice)
        tpot = advice.top.tpot_estimate()
        assert tpot.lo <= tpot.mean <= tpot.hi
        assert tpot.sources, "a THIRD_PARTY estimate must cite its source"

    def test_emits_a_runnable_command(self, advice: object) -> None:
        from specsim.report.advise import Advice

        assert isinstance(advice, Advice)
        command = serve_command(MODEL, advice.top.cfg, advice.table)
        assert command.startswith(f"vllm serve {MODEL}")
        assert "--tensor-parallel-size" in command

    def test_warns_about_the_data_parallel_incompatibility(self, advice: object) -> None:
        """A silent fallback deserves a loud warning every single time."""
        from specsim.report.advise import Advice

        assert isinstance(advice, Advice)
        if advice.table and table_is_worth_emitting(advice.table):
            assert any("data-parallel" in w for w in advice.warnings)

    def test_json_output_round_trips(self, advice: object) -> None:
        from specsim.report.advise import Advice

        assert isinstance(advice, Advice)
        payload = json.loads(json.dumps(advice_to_dict(advice)))
        assert payload["model"] == MODEL
        assert "num_speculative_tokens_per_batch_size" in payload
        assert payload["top"]["tpot_p90_ms"]["provenance"]


class TestDynamicTable:
    def test_ranges_are_contiguous_and_cover_the_whole_span(self) -> None:
        """A gap means concurrency that matches no entry. vLLM would fall back silently."""
        curve = [point(1, 5), point(8, 3), point(64, 2), point(256, 1)]
        table = dynamic_sd_table(curve, max_batch_size=256)
        assert table[0][0] == 1
        assert table[-1][1] == 256
        for (_, prev_end, _), (next_start, _, _) in itertools.pairwise(table):
            assert next_start == prev_end + 1

    def test_adjacent_equal_k_are_merged(self) -> None:
        curve = [point(1, 3), point(8, 3), point(64, 3), point(256, 1)]
        table = dynamic_sd_table(curve, max_batch_size=256)
        assert table == [(1, 255, 3), (256, 256, 1)]

    def test_constant_k_is_not_worth_emitting_as_a_schedule(self) -> None:
        """A schedule that never changes implies load-dependence we did not find."""
        curve = [point(1, 3), point(8, 3), point(64, 3)]
        table = dynamic_sd_table(curve, max_batch_size=64)
        assert not table_is_worth_emitting(table)

    def test_k_zero_is_representable(self) -> None:
        """K=0 is how vLLM expresses 'speculation off in this range'."""
        curve = [point(1, 4), point(128, 0)]
        table = dynamic_sd_table(curve, max_batch_size=256)
        assert table[-1][2] == 0

    def test_empty_curve_is_refused(self) -> None:
        with pytest.raises(ValueError, match="empty curve"):
            dynamic_sd_table([], max_batch_size=64)


class TestSpeculativeConfigPayload:
    def test_every_field_exists_in_the_pinned_vllm(self) -> None:
        cfg = DeployConfig(
            tp_size=1, max_num_seqs=64, max_num_batched_tokens=2048, dtype="bf16",
            kv_dtype="fp8", gpu_memory_utilization=0.9, enable_prefix_caching=True,
            proposer="eagle3", num_speculative_tokens=3,
        )
        payload = speculative_config(cfg, [(1, 63, 3), (64, 256, 1)])
        known = set(vllm_schema()["speculative_config_fields"])
        assert set(payload) <= known
        assert payload["num_speculative_tokens_per_batch_size"] == [[1, 63, 3], [64, 256, 1]]

    def test_semantics_match_the_pinned_documentation(self) -> None:
        """Inclusive ranges, three ints, K=0 disables."""
        meta = vllm_schema()["dynamic_sd"]
        assert meta["field"] == "num_speculative_tokens_per_batch_size"
        assert "INCLUSIVE" in meta["semantics"]
        assert meta["k_zero_disables"] is True

    def test_proposer_off_emits_no_speculative_config(self) -> None:
        cfg = DeployConfig(
            tp_size=1, max_num_seqs=64, max_num_batched_tokens=2048, dtype="bf16",
            kv_dtype="bf16", gpu_memory_utilization=0.9, enable_prefix_caching=True,
            proposer="off", num_speculative_tokens=0,
        )
        assert speculative_config(cfg) == {}
        assert "--speculative-config" not in serve_flags(MODEL, cfg)


class TestFlagDiff:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("--tensor-parallel-size 4", {"--tensor-parallel-size": "4"}),
            ("--tensor-parallel-size=4", {"--tensor-parallel-size": "4"}),
            ("--enable-prefix-caching", {"--enable-prefix-caching": "true"}),
            (
                "vllm serve some/model --max-num-seqs 512",
                {"--max-num-seqs": "512"},
            ),
        ],
    )
    def test_parses_what_people_actually_paste(
        self, raw: str, expected: dict[str, str]
    ) -> None:
        assert parse_current_flags(raw) == expected

    def test_reports_changes_additions_but_not_unrelated_flags(self) -> None:
        """specsim has no basis for recommending removal of flags it knows nothing about."""
        current = "--tensor-parallel-size 4 --max-num-seqs 512 --api-key secret"
        recommended = {"--tensor-parallel-size": "4", "--max-num-seqs": "128"}
        changes = flag_diff(current, recommended)
        rendered = [c.render() for c in changes]
        assert rendered == ["max-num-seqs 512 -> 128"]
        assert not any("api-key" in r for r in rendered)
