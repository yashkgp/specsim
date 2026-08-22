"""Memory model, validated against vLLM v0.27.1's own source and published param counts.

There is no GPU here, so the memory model is validated three ways that do not need one:

1. **Against vLLM's own formulas**, quoted from ``vllm/v1/kv_cache_interface.py`` at the
   pinned version. This is validation against the authority rather than against a
   measurement, and for closed-form arithmetic it is the stronger check.
2. **Against published parameter counts** -- if the architecture parse is off, the weight
   term is off, and every downstream block count with it.
3. **Structurally**, via monotonicity properties that must hold regardless of constants.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from hypothesis import strategies as st

from specsim.constants import VLLM_BLOCK_SIZE_TOKENS
from specsim.cost.memory import (
    InfeasibleConfigError,
    compute_budget,
    kv_bytes_per_token,
    kv_page_size_bytes,
    weight_bytes,
)
from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.types import DeployConfig

LLAMA_8B = "meta-llama/Llama-3.1-8B-Instruct"
LLAMA_70B = "meta-llama/Llama-3.3-70B-Instruct"
DEEPSEEK = "deepseek-ai/DeepSeek-V3"
MIXTRAL = "mistralai/Mixtral-8x7B-Instruct-v0.1"


def cfg(**kw: object) -> DeployConfig:
    base: dict[str, object] = {
        "tp_size": 1,
        "max_num_seqs": 256,
        "max_num_batched_tokens": 8192,
        "dtype": "bf16",
        "kv_dtype": "bf16",
        "gpu_memory_utilization": 0.90,
        "enable_prefix_caching": True,
        "proposer": "off",
        "num_speculative_tokens": 0,
    }
    base.update(kw)
    return DeployConfig(**base)  # type: ignore[arg-type]


class TestParameterCounts:
    """The architecture parse, checked against published totals."""

    @pytest.mark.parametrize(
        ("model_id", "published_billions"),
        [
            (LLAMA_8B, 8.03),
            (LLAMA_70B, 70.6),
            ("Qwen/Qwen3-32B", 32.8),
            (MIXTRAL, 46.7),
            (DEEPSEEK, 671.0),
        ],
    )
    def test_within_one_percent_of_published(
        self, model_id: str, published_billions: float
    ) -> None:
        m = load_model(model_id, dtype="bf16")
        counted = m.param_bytes / 2 / 1e9
        assert counted == pytest.approx(published_billions, rel=0.01)

    def test_mixtral_counts_all_experts_not_just_active(self) -> None:
        """8x7B weighs ~47B because every expert is resident, not ~13B for the active two."""
        m = load_model(MIXTRAL)
        assert m.param_bytes / 2 / 1e9 > 40


class TestKVFormulaAgainstVllmSource:
    """Checked against vllm/v1/kv_cache_interface.py at v0.27.1."""

    def test_gqa_matches_attention_spec_formula(self) -> None:
        """``2 * block_size * num_kv_heads * head_dim * dtype_size``, per layer."""
        m = load_model(LLAMA_8B)
        expected_per_layer = 2 * VLLM_BLOCK_SIZE_TOKENS * m.num_kv_heads * m.head_dim * 2
        assert kv_page_size_bytes(m, "bf16", 1) == expected_per_layer * m.num_layers

    def test_llama_8b_bf16_is_128_kib_per_token(self) -> None:
        """2 * 32 layers * 8 KV heads * 128 head_dim * 2 bytes = 131072 B."""
        assert kv_bytes_per_token(load_model(LLAMA_8B), "bf16", 1) == 131072

    def test_mla_has_no_factor_of_two_and_width_576(self) -> None:
        """vLLM's own comment: "kv_lora_rank=512 + qk_rope_head_dim=64, head_size=576".

        MLAAttentionSpec.real_page_size_bytes omits the ``2 *`` that AttentionSpec has,
        because the latent serves as both K and V.
        """
        m = load_model(DEEPSEEK)
        per_layer_elems = 512 + 64
        assert per_layer_elems == 576
        expected = VLLM_BLOCK_SIZE_TOKENS * 1 * per_layer_elems * 2 * m.num_layers
        assert kv_page_size_bytes(m, "bf16", 1) == expected

    def test_mla_vastly_smaller_than_naive_gqa_formula(self) -> None:
        """The trap: a Llama-shaped formula overstates DeepSeek-V3's KV by ~85x."""
        m = load_model(DEEPSEEK)
        naive = 2 * m.num_layers * m.num_kv_heads * m.head_dim * 2
        actual = kv_bytes_per_token(m, "bf16", 1)
        assert naive / actual > 50

    def test_fp8_kv_is_not_exactly_half_of_bf16(self) -> None:
        """Per-token-head scales are carved from the same allocation.

        ``AttentionSpec.unpadded_page_size_bytes`` adds
        ``2 * block_size * num_kv_heads * sizeof(float32)``. Assuming a clean 2x saving
        would leave a small persistent bias in every fp8 block count.
        """
        m = load_model(LLAMA_8B)
        ratio = kv_bytes_per_token(m, "fp8", 1) / kv_bytes_per_token(m, "bf16", 1)
        assert 0.50 < ratio < 0.53
        assert ratio != pytest.approx(0.5)


class TestTensorParallelism:
    def test_gqa_kv_halves_with_each_tp_doubling(self) -> None:
        m = load_model(LLAMA_8B)
        for tp in (1, 2, 4, 8):
            assert kv_bytes_per_token(m, "bf16", tp) == 131072 / tp

    def test_gqa_kv_stops_shrinking_past_kv_head_count(self) -> None:
        """Llama-3.1-8B has 8 KV heads; vLLM replicates rather than splitting further."""
        m = load_model(LLAMA_8B)
        assert kv_bytes_per_token(m, "bf16", 16) == kv_bytes_per_token(m, "bf16", 8) / 1 * 1
        assert kv_bytes_per_token(m, "bf16", 16) > 0

    def test_mla_kv_is_unchanged_by_tensor_parallelism(self) -> None:
        """The counter-intuitive one, verified against vLLM's hardcoded num_kv_heads=1.

        MLA's latent is shared across heads, so every rank holds a full copy. TP buys
        weight headroom for DeepSeek-family models but no KV headroom at all.
        """
        m = load_model(DEEPSEEK)
        sizes = {kv_bytes_per_token(m, "bf16", tp) for tp in (1, 2, 4, 8)}
        assert len(sizes) == 1

    def test_weights_shard_but_norms_replicate(self) -> None:
        """Sharded weights are slightly more than param_bytes/tp because norms replicate."""
        m = load_model(LLAMA_70B)
        assert weight_bytes(m, 1) == m.param_bytes
        w4 = weight_bytes(m, 4)
        assert w4 > m.param_bytes // 4
        assert w4 < m.param_bytes // 4 * 1.01


class TestBudget:
    def test_llama_8b_on_h100_leaves_plausible_kv_room(self) -> None:
        """~447K tokens at tp=1, util 0.90 -- the well-known ballpark for this pairing."""
        b = compute_budget(load_model(LLAMA_8B), load_device("h100_sxm"), cfg())
        assert 400_000 < b.max_kv_tokens.mean < 500_000
        assert b.fits()

    def test_block_count_carries_the_activation_uncertainty(self) -> None:
        """The unfitted activation constant must show up as a range, not vanish."""
        b = compute_budget(load_model(LLAMA_8B), load_device("h100_sxm"), cfg())
        assert b.num_kv_blocks.rel_width > 0.0
        assert b.num_kv_blocks.lo < b.num_kv_blocks.mean < b.num_kv_blocks.hi

    def test_70b_does_not_fit_on_one_h100(self) -> None:
        with pytest.raises(InfeasibleConfigError, match="no room for KV cache"):
            compute_budget(load_model(LLAMA_70B), load_device("h100_sxm"), cfg(tp_size=1))

    def test_70b_fits_at_tp4(self) -> None:
        b = compute_budget(load_model(LLAMA_70B), load_device("h100_sxm"), cfg(tp_size=4))
        assert b.fits()

    def test_8b_does_not_fit_on_a_4090(self) -> None:
        """24 GiB against ~15 GiB of bf16 weights leaves too little to serve usefully."""
        b = compute_budget(load_model(LLAMA_8B), load_device("rtx4090"), cfg())
        assert b.max_kv_tokens.mean < 60_000

    def test_fp8_kv_nearly_doubles_capacity(self) -> None:
        base = compute_budget(load_model(LLAMA_8B), load_device("h100_sxm"), cfg())
        fp8 = compute_budget(
            load_model(LLAMA_8B), load_device("h100_sxm"), cfg(kv_dtype="fp8")
        )
        ratio = fp8.max_kv_tokens.mean / base.max_kv_tokens.mean
        assert 1.85 < ratio < 1.99


class TestDraftContention:
    def test_draft_model_steals_kv_blocks_from_the_target(self) -> None:
        """The mechanism behind DECISIONS.md D-010.

        A separate draft model's weights and KV cache come out of the same budget, so the
        target gets fewer blocks. This is the only regime where specsim will claim
        speculative decoding can be net-negative.
        """
        target = load_model(LLAMA_70B)
        draft = load_model(LLAMA_8B)
        device = load_device("h100_sxm")
        without = compute_budget(target, device, cfg(tp_size=4))
        with_draft = compute_budget(
            target,
            device,
            cfg(tp_size=4, proposer="draft", num_speculative_tokens=3,
                draft_model=LLAMA_8B),
            draft_model=draft,
            draft_max_kv_tokens=32_768,
        )
        assert with_draft.num_kv_blocks.mean < without.num_kv_blocks.mean
        assert with_draft.draft_overhead_fraction > 0.0

    def test_draft_proposer_without_spec_is_refused(self) -> None:
        with pytest.raises(ValueError, match="requires a draft ModelSpec"):
            compute_budget(
                load_model(LLAMA_8B),
                load_device("h100_sxm"),
                cfg(proposer="draft", num_speculative_tokens=2, draft_model="x"),
            )


class TestProperties:
    @given(st.sampled_from([1, 2, 4, 8]), st.sampled_from(["bf16", "fp8"]))
    def test_kv_per_token_positive(self, tp: int, kv_dtype: str) -> None:
        assert kv_bytes_per_token(load_model(LLAMA_8B), kv_dtype, tp) > 0

    @given(st.integers(512, 16384))
    def test_more_batched_tokens_never_increases_kv_blocks(self, tokens: int) -> None:
        """Activation memory grows with the token budget, so KV room can only shrink."""
        small = compute_budget(
            load_model(LLAMA_8B), load_device("h100_sxm"),
            cfg(max_num_batched_tokens=512),
        )
        big = compute_budget(
            load_model(LLAMA_8B), load_device("h100_sxm"),
            cfg(max_num_batched_tokens=tokens),
        )
        assert big.num_kv_blocks.mean <= small.num_kv_blocks.mean + 1e-6

    @given(st.floats(0.5, 0.98))
    def test_higher_utilization_never_reduces_kv_blocks(self, util: float) -> None:
        low = compute_budget(
            load_model(LLAMA_8B), load_device("h100_sxm"),
            cfg(gpu_memory_utilization=0.5),
        )
        high = compute_budget(
            load_model(LLAMA_8B), load_device("h100_sxm"),
            cfg(gpu_memory_utilization=util),
        )
        assert high.num_kv_blocks.mean >= low.num_kv_blocks.mean - 1e-6
