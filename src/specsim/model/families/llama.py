"""Llama / Mistral dense decoder blocks with GQA."""

from __future__ import annotations

from typing import Any

from specsim.types import ModelSpec


def attn_kind_for(num_attn_heads: int, num_kv_heads: int) -> str:
    if num_kv_heads == 1:
        return "mqa"
    if num_kv_heads == num_attn_heads:
        return "mha"
    return "gqa"


def dense_param_count(
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    num_attn_heads: int,
    num_kv_heads: int,
    head_dim: int,
    vocab_size: int,
    tie_embeddings: bool = False,
) -> int:
    """Parameter count for a Llama-style dense stack.

    Per layer: Q/K/V/O projections (K and V narrowed by GQA), a three-matrix SwiGLU MLP,
    and two RMSNorms. Plus token embeddings, a final norm, and an LM head that may be
    tied to the embeddings.
    """
    q = hidden_size * num_attn_heads * head_dim
    k = hidden_size * num_kv_heads * head_dim
    v = k
    o = num_attn_heads * head_dim * hidden_size
    mlp = 3 * hidden_size * intermediate_size
    norms = 2 * hidden_size
    per_layer = q + k + v + o + mlp + norms

    embed = vocab_size * hidden_size
    head = 0 if tie_embeddings else vocab_size * hidden_size
    return num_layers * per_layer + embed + head + hidden_size


def parse(raw: dict[str, Any], *, hf_id: str, dtype_bytes: int) -> ModelSpec:
    hidden_size = int(raw["hidden_size"])
    num_attn_heads = int(raw["num_attention_heads"])
    num_kv_heads = int(raw.get("num_key_value_heads", num_attn_heads))
    # Newer configs carry head_dim explicitly; older Llama ones imply it.
    head_dim = int(raw.get("head_dim") or hidden_size // num_attn_heads)
    num_layers = int(raw["num_hidden_layers"])
    vocab_size = int(raw["vocab_size"])
    intermediate_size = int(raw["intermediate_size"])

    params = dense_param_count(
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_attn_heads=num_attn_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        vocab_size=vocab_size,
        tie_embeddings=bool(raw.get("tie_word_embeddings", False)),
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
        is_moe=False,
        num_experts=None,
        experts_per_token=None,
        attn_kind=attn_kind_for(num_attn_heads, num_kv_heads),
        param_bytes=params * dtype_bytes,
    )
