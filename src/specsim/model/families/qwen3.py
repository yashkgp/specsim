"""Qwen2 / Qwen3 dense blocks.

Structurally Llama-like for cost purposes: GQA attention plus a SwiGLU MLP. Qwen3 carries
an explicit ``head_dim`` that is *not* ``hidden_size / num_attention_heads`` -- Qwen3-32B
has hidden 5120 over 64 heads (80) but a head_dim of 128 -- so reading it from the config
rather than deriving it matters.
"""

from __future__ import annotations

from typing import Any

from specsim.model.families import llama
from specsim.types import ModelSpec


def parse(raw: dict[str, Any], *, hf_id: str, dtype_bytes: int) -> ModelSpec:
    spec = llama.parse(raw, hf_id=hf_id, dtype_bytes=dtype_bytes)
    if "head_dim" not in raw:
        return spec
    # llama.parse already prefers an explicit head_dim; assert the invariant rather than
    # recompute, so a future refactor that drops it fails loudly here.
    assert spec.head_dim == int(raw["head_dim"])
    return spec
