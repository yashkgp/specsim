"""DeepSeek-V2/V3: Multi-head Latent Attention (MLA) over a sparse MoE stack.

MLA is the one architecture where a Llama-shaped KV formula is not merely imprecise but
wrong by more than an order of magnitude, so it gets its own parser and its own explicit
cache geometry.

**What MLA actually caches.** Instead of a full K and V per head, MLA caches a single
compressed latent ``c_KV`` of width ``kv_lora_rank``, shared across all heads, plus a
decoupled RoPE key of width ``qk_rope_head_dim``. So per token per layer:

    mla_cache_elems = kv_lora_rank + qk_rope_head_dim

For DeepSeek-V3 that is 512 + 64 = **576** elements. The naive GQA formula
``2 * num_kv_heads * head_dim`` would give ``2 * 128 * 128 = 32768`` -- **56.9x larger**.
A tool that got this wrong would conclude DeepSeek-V3 needs 57x the KV memory it does,
reject every workable config during the memory prune, and recommend nonsense. Note in
particular that there is no factor of two: the latent serves as both K and V.

The stack is also mixed: ``first_k_dense_replace`` leading layers use a conventional dense
MLP, and the rest are MoE. Both are counted.
"""

from __future__ import annotations

from typing import Any

from specsim.types import ModelSpec


def mla_cache_elems_per_token_per_layer(kv_lora_rank: int, qk_rope_head_dim: int) -> int:
    """Cached elements per token per layer under MLA: the latent plus the RoPE key."""
    return kv_lora_rank + qk_rope_head_dim


def parse(raw: dict[str, Any], *, hf_id: str, dtype_bytes: int) -> ModelSpec:
    hidden_size = int(raw["hidden_size"])
    num_layers = int(raw["num_hidden_layers"])
    num_attn_heads = int(raw["num_attention_heads"])
    num_kv_heads = int(raw.get("num_key_value_heads", num_attn_heads))
    vocab_size = int(raw["vocab_size"])
    intermediate_size = int(raw["intermediate_size"])

    kv_lora_rank = int(raw["kv_lora_rank"])
    qk_rope_head_dim = int(raw["qk_rope_head_dim"])
    qk_nope_head_dim = int(raw["qk_nope_head_dim"])
    v_head_dim = int(raw["v_head_dim"])
    q_lora_rank = int(raw["q_lora_rank"]) if raw.get("q_lora_rank") else 0

    num_experts = int(raw["n_routed_experts"])
    experts_per_token = int(raw["num_experts_per_tok"])
    num_shared = int(raw.get("n_shared_experts") or 0)
    moe_intermediate = int(raw["moe_intermediate_size"])
    first_dense = int(raw.get("first_k_dense_replace", 0))

    # -- MLA attention parameters, per layer ------------------------------------
    qk_head_dim = qk_nope_head_dim + qk_rope_head_dim
    if q_lora_rank:
        q_params = (
            hidden_size * q_lora_rank
            + q_lora_rank
            + q_lora_rank * num_attn_heads * qk_head_dim
        )
    else:
        q_params = hidden_size * num_attn_heads * qk_head_dim
    kv_down = hidden_size * (kv_lora_rank + qk_rope_head_dim) + kv_lora_rank
    kv_up = kv_lora_rank * num_attn_heads * (qk_nope_head_dim + v_head_dim)
    o_proj = num_attn_heads * v_head_dim * hidden_size
    attn_params = q_params + kv_down + kv_up + o_proj

    # -- feed-forward, per layer ------------------------------------------------
    dense_mlp = 3 * hidden_size * intermediate_size
    moe_mlp = (
        num_experts * 3 * hidden_size * moe_intermediate
        + num_shared * 3 * hidden_size * moe_intermediate
        + hidden_size * num_experts  # router gate
    )
    norms = 2 * hidden_size

    params = (
        first_dense * (attn_params + dense_mlp + norms)
        + (num_layers - first_dense) * (attn_params + moe_mlp + norms)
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
        # head_dim is reported for roofline purposes; it is deliberately NOT what the KV
        # cache is sized from under MLA. cost/memory.py branches on attn_kind.
        head_dim=qk_head_dim,
        vocab_size=vocab_size,
        is_moe=True,
        num_experts=num_experts,
        experts_per_token=experts_per_token,
        attn_kind="mla",
        param_bytes=params * dtype_bytes,
        kv_lora_rank=kv_lora_rank,
        qk_rope_head_dim=qk_rope_head_dim,
    )
