"""Memory footprint: weights, KV cache, activations, and available KV blocks.

This module is closed-form and needs no profiling -- it is arithmetic over the model
architecture. That makes it the one part of specsim whose accuracy does not depend on
having a GPU, and it is validated directly against available-KV-block counts that vLLM
prints at startup.

It is also the most expensive place to be wrong. The memory model gates the search
prune: overestimate the footprint and workable configs are silently discarded before the
simulator ever sees them; underestimate it and specsim recommends a config that OOMs.

The one term that is genuinely estimated rather than derived is the activation peak
(:func:`activation_peak_bytes`), because vLLM measures it empirically with a profiling
run at startup and the constant depends on kernel implementation details. It is the
declared soft spot of this module.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.constants import (
    ACTIVATION_BYTES_PER_TOKEN_PER_HIDDEN,
    ACTIVATION_REL_UNCERTAINTY,
    NON_TORCH_OVERHEAD_BYTES,
    VLLM_BLOCK_SIZE_TOKENS,
)
from specsim.hw.device import dtype_bytes
from specsim.types import (
    DeployConfig,
    DeviceSpec,
    Estimate,
    Fidelity,
    ModelSpec,
    Provenance,
)


class InfeasibleConfigError(ValueError):
    """Raised when weights plus overhead leave no room for any KV cache at all."""


def kv_page_size_bytes(model: ModelSpec, kv_dtype: str, tp_size: int) -> int:
    """Bytes for one vLLM KV block, mirroring vLLM's own ``page_size_bytes``.

    This is the primitive rather than a per-token figure, because vLLM's fp8 path adds a
    per-block scale allocation that does not divide evenly into tokens. Structured to
    match ``vllm/v1/kv_cache_interface.py`` at v0.27.1 so the two can be diffed:

    ``AttentionSpec.real_page_size_bytes``::

        2 * block_size * num_kv_heads * head_dim * dtype_size

    ``FullAttentionSpec.real_page_size_bytes`` refines this to the asymmetric form
    ``block_size * num_kv_heads * (head_size + head_size_v) * dtype_size``, which reduces
    to the above whenever the V head width equals the K head width.

    ``MLAAttentionSpec.real_page_size_bytes``::

        storage_block_size * num_kv_heads * head_dim * dtype_size

    with two differences that matter enormously: **no factor of two** (the latent serves
    as both K and V) and ``num_kv_heads=1``, hardcoded at
    ``vllm/model_executor/layers/attention/mla_attention.py:1146``. vLLM's own comment
    pins the width: *"V3.2 main MLA: 656-byte custom layout (kv_lora_rank=512 +
    qk_rope_head_dim=64, head_size=576)"*.

    Because MLA's ``num_kv_heads`` is 1 on every rank rather than sharded, **tensor
    parallelism does not reduce MLA KV-cache memory per GPU.** TP buys weight headroom
    only. Capacity plans for DeepSeek-family models that assume otherwise will be wrong,
    and this is verified against vLLM's source rather than inferred.

    ``AttentionSpec.unpadded_page_size_bytes`` additionally budgets per-token-head
    quantisation scales out of the same allocation, so fp8 KV is *not* exactly half of
    bf16 KV -- a detail that would otherwise show up as a small persistent bias.
    """
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    elem = dtype_bytes(kv_dtype)
    block = VLLM_BLOCK_SIZE_TOKENS

    if model.attn_kind == "mla":
        assert model.kv_lora_rank is not None  # guaranteed by ModelSpec.__post_init__
        assert model.qk_rope_head_dim is not None
        head_dim = model.kv_lora_rank + model.qk_rope_head_dim
        per_layer = block * 1 * head_dim * elem
        num_kv_heads = 1
    else:
        num_kv_heads = _kv_heads_per_rank(model, tp_size)
        # head_size + head_size_v; specsim's ModelSpec carries a single head_dim, so K
        # and V widths are equal here. Kept in this form to match vLLM's structure.
        per_layer = block * num_kv_heads * (model.head_dim + model.head_dim) * elem

    if elem == 1:
        # KVQuantMode.is_per_token_head: two fp32 scales per token per KV head, carved
        # from the same KV allocation. See AttentionSpec.unpadded_page_size_bytes.
        per_layer += 2 * block * num_kv_heads * 4

    return per_layer * model.num_layers


def _kv_heads_per_rank(model: ModelSpec, tp_size: int) -> int:
    """KV heads resident on one rank.

    vLLM replicates KV heads rather than splitting them fractionally when they do not
    divide the TP degree evenly, so the per-GPU cache stops shrinking past
    ``tp_size == num_kv_heads``. Llama-3.1-8B has 8 KV heads, so tp=16 would gain
    nothing on this axis.
    """
    if model.num_kv_heads % tp_size != 0:
        return 1
    return model.num_kv_heads // tp_size


def kv_bytes_per_token(model: ModelSpec, kv_dtype: str, tp_size: int) -> float:
    """KV-cache bytes for one token across all layers on one GPU.

    Derived from :func:`kv_page_size_bytes` rather than computed independently, so the
    two can never disagree. Non-integral under fp8 because of the per-block scale
    allocation.
    """
    return kv_page_size_bytes(model, kv_dtype, tp_size) / VLLM_BLOCK_SIZE_TOKENS


def kv_bytes_per_block(model: ModelSpec, kv_dtype: str, tp_size: int) -> int:
    """Alias for :func:`kv_page_size_bytes`, kept for the name the spec uses."""
    return kv_page_size_bytes(model, kv_dtype, tp_size)


def weight_bytes(model: ModelSpec, tp_size: int) -> int:
    """Model weight bytes resident on one GPU under tensor parallelism.

    vLLM shards the large tensors -- QKV and O by head, MLP by intermediate dim,
    embeddings and LM head by vocab -- while RMSNorm scales stay replicated on every
    rank. The replicated portion is small (``2 * num_layers * hidden_size`` elements) but
    it is the difference between a formula that is exact and one that is merely close, and
    at tp=8 on a 70B model it is the kind of few-hundred-MB error that flips a
    borderline config.
    """
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if tp_size == 1:
        return model.param_bytes

    bytes_per_elem = model.param_bytes / _total_param_elems(model)
    replicated_elems = 2 * model.num_layers * model.hidden_size + model.hidden_size
    replicated = int(replicated_elems * bytes_per_elem)
    sharded = model.param_bytes - replicated
    return sharded // tp_size + replicated


def _total_param_elems(model: ModelSpec) -> int:
    """Parameter *count*, recovered from ``param_bytes`` and the weight dtype width.

    ``ModelSpec`` stores bytes rather than a count, so this divides back out. Both 1- and
    2-byte dtypes are possible; we infer from the ratio being integral.
    """
    for width in (2, 1, 4):
        if model.param_bytes % width == 0:
            return model.param_bytes // width
    return model.param_bytes  # pragma: no cover -- param_bytes is always a multiple


def activation_peak_bytes(model: ModelSpec, cfg: DeployConfig) -> Estimate:
    """Peak transient activation memory for one forward pass.

    Scales with ``max_num_batched_tokens * hidden_size * dtype_bytes`` times a constant
    that absorbs how many live intermediates a step holds at once -- QKV output, the
    attention output, and the widest MLP intermediate. The constant is the single
    empirically-fitted number in this module and it is **not** fitted from our own
    measurement (there is none); it is a documented estimate carrying a deliberately wide
    interval. See ``constants.py`` and DECISIONS.md D-006.

    vLLM itself determines this by running a profiling forward pass at startup, which is
    why its own reported KV-block count is the right thing to validate against rather
    than this term in isolation.
    """
    elem = dtype_bytes(cfg.dtype)
    base = (
        cfg.max_num_batched_tokens
        * model.hidden_size
        * elem
        * ACTIVATION_BYTES_PER_TOKEN_PER_HIDDEN
    )
    # The MoE path materialises expert inputs for experts_per_token routes at once.
    if model.is_moe and model.experts_per_token is not None:
        base *= 1.0 + 0.5 * (model.experts_per_token - 1)
    return Estimate.from_rel(
        base,
        ACTIVATION_REL_UNCERTAINTY,
        Fidelity.ANALYTIC,
        Provenance.DERIVED,
    )


@dataclass(frozen=True)
class MemoryBudget:
    """Where the memory on one GPU goes, and what is left for KV."""

    device: str
    total_bytes: int
    budget_bytes: int
    """``total_bytes * gpu_memory_utilization`` -- what vLLM is permitted to use."""
    weight_bytes: int
    draft_weight_bytes: int
    draft_kv_bytes: int
    non_torch_bytes: int
    activation: Estimate
    kv_bytes_per_block: int
    num_kv_blocks: Estimate
    """Blocks available to the *target* model, after draft overhead."""

    @property
    def max_kv_tokens(self) -> Estimate:
        """Total tokens of KV cache the target model can hold."""
        return self.num_kv_blocks * VLLM_BLOCK_SIZE_TOKENS

    @property
    def draft_overhead_bytes(self) -> int:
        return self.draft_weight_bytes + self.draft_kv_bytes

    @property
    def draft_overhead_fraction(self) -> float:
        """Draft overhead as a fraction of what would otherwise be KV cache.

        This is the number behind the one regime where speculative decoding can be
        net-negative: a draft model that eats 15% of the KV cache raises the preemption
        rate, and enough preemption outweighs a good acceptance rate. See DECISIONS.md
        D-010.
        """
        kv_without_draft = self.num_kv_blocks.mean * self.kv_bytes_per_block
        denom = kv_without_draft + self.draft_overhead_bytes
        if denom <= 0:
            return 0.0
        return self.draft_overhead_bytes / denom

    def fits(self) -> bool:
        return self.num_kv_blocks.mean >= 1.0

    def summary(self) -> str:
        gib = 1 << 30
        lines = [
            f"{self.device}: {self.total_bytes / gib:.1f} GiB total, "
            f"{self.budget_bytes / gib:.1f} GiB budget",
            f"  weights          {self.weight_bytes / gib:7.2f} GiB",
            f"  activations      {self.activation.mean / gib:7.2f} GiB  "
            f"[{self.activation.fidelity.name}]",
            f"  non-torch        {self.non_torch_bytes / gib:7.2f} GiB",
        ]
        if self.draft_overhead_bytes:
            lines.append(
                f"  draft overhead   {self.draft_overhead_bytes / gib:7.2f} GiB  "
                f"({self.draft_overhead_fraction * 100:.1f}% of would-be KV)"
            )
        lines.append(
            f"  -> KV blocks     {self.num_kv_blocks.mean:7.0f}  "
            f"({self.max_kv_tokens.mean:,.0f} tokens)"
        )
        return "\n".join(lines)


def compute_budget(
    model: ModelSpec,
    device: DeviceSpec,
    cfg: DeployConfig,
    *,
    draft_model: ModelSpec | None = None,
    draft_max_kv_tokens: int = 0,
) -> MemoryBudget:
    """Full memory accounting for one config on one GPU.

    ``draft_max_kv_tokens`` is how much KV the draft model is provisioned, which for a
    separate draft model is the term that competes directly with the target's cache.
    """
    if cfg.proposer == "draft" and draft_model is None:
        raise ValueError(
            "proposer='draft' requires a draft ModelSpec so its weights and KV cache can "
            "be charged against the target's KV budget -- that contention is the point"
        )

    budget = int(device.hbm_capacity_bytes * cfg.gpu_memory_utilization)
    w = weight_bytes(model, cfg.tp_size)
    act = activation_peak_bytes(model, cfg)

    draft_w = 0
    draft_kv = 0
    if draft_model is not None and cfg.proposer == "draft":
        draft_w = weight_bytes(draft_model, cfg.tp_size)
        draft_kv_tokens = draft_max_kv_tokens or cfg.max_num_seqs * 2048
        draft_kv = int(
            kv_bytes_per_token(draft_model, cfg.kv_dtype, cfg.tp_size) * draft_kv_tokens
        )

    per_block = kv_bytes_per_block(model, cfg.kv_dtype, cfg.tp_size)
    fixed = w + draft_w + draft_kv + NON_TORCH_OVERHEAD_BYTES

    # Subtracting the activation Estimate propagates its interval into the block count,
    # which is what makes "how many blocks do I get" an honest range rather than a
    # single number resting on an unfitted constant.
    remaining = (act * -1.0) + float(budget - fixed)
    if remaining.mean <= 0:
        raise InfeasibleConfigError(
            f"{model.hf_id} at tp={cfg.tp_size} on {device.name}: weights "
            f"({w / (1 << 30):.1f} GiB) plus overhead exceed the "
            f"{budget / (1 << 30):.1f} GiB budget -- no room for KV cache. "
            "Increase tp_size or gpu_memory_utilization."
        )

    blocks = remaining / float(per_block)
    blocks = Estimate(
        mean=max(0.0, blocks.mean),
        lo=max(0.0, blocks.lo),
        hi=max(0.0, blocks.hi),
        fidelity=blocks.fidelity,
        provenance=blocks.provenance,
        sources=blocks.sources,
    )

    return MemoryBudget(
        device=device.name,
        total_bytes=device.hbm_capacity_bytes,
        budget_bytes=budget,
        weight_bytes=w,
        draft_weight_bytes=draft_w,
        draft_kv_bytes=draft_kv,
        non_torch_bytes=NON_TORCH_OVERHEAD_BYTES,
        activation=act,
        kv_bytes_per_block=per_block,
        num_kv_blocks=blocks,
    )
