"""Mixtral: dense GQA attention with a sparse MoE feed-forward block.

V1 assumes **uniform expert routing**. Real deployments see skewed routing, which makes
the busiest expert -- not the average -- set the step time. That is a declared non-goal
(README) and every MoE recommendation carries a warning in output. This parser records the
expert geometry so the warning can be specific about what was assumed.
"""

from __future__ import annotations

from typing import Any

from specsim.model.families.llama import attn_kind_for
from specsim.types import ModelSpec


def parse(raw: dict[str, Any], *, hf_id: str, dtype_bytes: int) -> ModelSpec:
    hidden_size = int(raw["hidden_size"])
    num_attn_heads = int(raw["num_attention_heads"])
    num_kv_heads = int(raw.get("num_key_value_heads", num_attn_heads))
    head_dim = int(raw.get("head_dim") or hidden_size // num_attn_heads)
    num_layers = int(raw["num_hidden_layers"])
    vocab_size = int(raw["vocab_size"])
    intermediate_size = int(raw["intermediate_size"])
    num_experts = int(raw["num_local_experts"])
    experts_per_token = int(raw["num_experts_per_tok"])

    q = hidden_size * num_attn_heads * head_dim
    kv = 2 * hidden_size * num_kv_heads * head_dim
    o = num_attn_heads * head_dim * hidden_size
    # Every expert holds a full SwiGLU triple; all are resident in HBM even though only
    # experts_per_token run per token. This is why Mixtral-8x7B weighs ~47B, not ~13B.
    experts = num_experts * 3 * hidden_size * intermediate_size
    gate = hidden_size * num_experts
    norms = 2 * hidden_size
    per_layer = q + kv + o + experts + gate + norms

    params = (
        num_layers * per_layer
        + 2 * vocab_size * hidden_size
        + hidden_size
    )

    return ModelSpec(
        hf_id=hf_id,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attn_heads=num_attn_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        is_moe=True,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        attn_kind=attn_kind_for(num_attn_heads, num_kv_heads),
        param_bytes=params * dtype_bytes,
    )
