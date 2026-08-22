"""Roofline step-time model.

A decode-or-mixed forward pass on one GPU decomposes into three terms that scale
differently, which is the whole reason speculative decoding's value depends on load::

    t_forward(batched_tokens, kv_tokens)
        = c_fixed                        # stream the weights once  -- constant
        + c_kv     * kv_tokens           # stream the KV cache      -- context-linear
        + c_compute * batched_tokens     # tensor-core GEMMs        -- token-linear

Each coefficient is derived from datasheet bandwidth or FLOPs and the model architecture,
then scaled by an achieved-fraction-of-peak efficiency from :mod:`specsim.constants`.

Why this shape explains the speculative-decoding crossover
----------------------------------------------------------
At batch 1 the pass is dominated by ``c_fixed`` -- you pay to read 16 GB of weights
whether you are verifying one token or thirty-two. So widening the batch to ``B*(k+1)``
for verification is nearly free, and large ``k`` wins outright.

As ``B`` grows, ``c_compute * B * (k+1)`` overtakes ``c_fixed``. Verification cost becomes
roughly linear in ``k``, while expected tokens per round grows sub-linearly (each
additional draft position has lower cumulative acceptance). The two curves cross, and past
that point smaller ``k`` is better.

Both regimes fall out of the same three coefficients, which is why this model can produce
an optimal-``k``-versus-load curve rather than needing one measurement per operating point.
"""

from __future__ import annotations

from dataclasses import dataclass

from specsim.constants import (
    EAGLE_DRAFT_LAYERS,
    EFFICIENCY_REL_UNCERTAINTY,
    HBM_KV_READ_EFFICIENCY,
    HBM_WEIGHT_READ_EFFICIENCY,
    NGRAM_DRAFT_COST_FRACTION,
    PER_STEP_OVERHEAD_S,
    REJECTION_SAMPLER_COST_PER_TOKEN_S,
    TENSOR_CORE_EFFICIENCY,
)
from specsim.cost.memory import kv_bytes_per_token, weight_bytes
from specsim.hw.device import dtype_bytes, peak_flops_for
from specsim.types import (
    DeployConfig,
    DeviceSpec,
    Estimate,
    Fidelity,
    ModelSpec,
    Provenance,
)

CALIBRATED_DEVICE = "h100_sxm"
"""The only device whose efficiency factors are calibrated against published measurement."""

CALIBRATION_SOURCE = "specdecode-bench"


def _coefficient(
    value: float, device: DeviceSpec, *, rel: float = EFFICIENCY_REL_UNCERTAINTY
) -> Estimate:
    """Wrap a derived coefficient with the right fidelity for the target device.

    On the calibrated device the efficiencies came from a published fit, so the result is
    ``INTERPOLATED``/``THIRD_PARTY``. Anywhere else the same factors are being carried to
    hardware they were never measured on, which is ``EXTRAPOLATED``/``VENDOR_SPEC`` -- and
    specsim refuses to print those without ``--allow-analytic``.
    """
    if device.name == CALIBRATED_DEVICE:
        return Estimate.from_rel(
            value,
            rel,
            Fidelity.INTERPOLATED,
            Provenance.THIRD_PARTY,
            sources=(CALIBRATION_SOURCE,),
        )
    return Estimate.from_rel(value, rel * 2, Fidelity.EXTRAPOLATED, Provenance.VENDOR_SPEC)


@dataclass(frozen=True)
class LinearStepModel:
    """Three coefficients and the forward-time function they define."""

    c_fixed: Estimate
    """Seconds to stream the resident weights once."""
    c_kv: Estimate
    """Seconds per token of KV cache read."""
    c_compute: Estimate
    """Seconds per batched token of tensor-core work."""
    label: str = "target"

    def forward_time(self, num_batched_tokens: int, sum_kv_len: int) -> Estimate:
        """Time for one forward pass over ``num_batched_tokens`` against ``sum_kv_len`` KV."""
        if num_batched_tokens < 0 or sum_kv_len < 0:
            raise ValueError("token counts must be non-negative")
        return (
            self.c_fixed
            + self.c_kv * float(sum_kv_len)
            + self.c_compute * float(num_batched_tokens)
        )

    def is_memory_bound(self, num_batched_tokens: int, sum_kv_len: int) -> bool:
        """Whether the constant and context terms still dominate the token-linear one.

        This is the predicate behind "large k is nearly free": while a pass is
        memory-bound, widening it costs almost nothing.
        """
        token_linear = self.c_compute.mean * num_batched_tokens
        rest = self.c_fixed.mean + self.c_kv.mean * sum_kv_len
        return token_linear < rest


def target_step_model(
    model: ModelSpec, device: DeviceSpec, cfg: DeployConfig
) -> LinearStepModel:
    """Roofline coefficients for the target model's forward pass on one GPU."""
    w_bytes = weight_bytes(model, cfg.tp_size)
    kv_bytes = kv_bytes_per_token(model, cfg.kv_dtype, cfg.tp_size)

    c_fixed = w_bytes / (device.hbm_bandwidth_bytes_s * HBM_WEIGHT_READ_EFFICIENCY)
    c_kv = kv_bytes / (device.hbm_bandwidth_bytes_s * HBM_KV_READ_EFFICIENCY)

    # Two FLOPs (a multiply and an add) per parameter per token. For MoE only the routed
    # experts do work, so the *active* parameter count drives compute even though the full
    # count drives memory -- the distinction that makes Mixtral cheap to run and expensive
    # to hold.
    #
    # Divided by tp_size: tensor parallelism shards the heads and the MLP intermediate
    # dimension, so each rank issues 1/tp of the FLOPs. Omitting this would leave the
    # token-linear term independent of tp, which understates what tensor parallelism buys
    # at high concurrency -- exactly the regime where the compute term decides whether
    # speculation still pays.
    active_params = _active_param_count(model)
    c_compute = (2.0 * active_params) / (
        peak_flops_for(device, cfg.dtype) * TENSOR_CORE_EFFICIENCY * cfg.tp_size
    )

    return LinearStepModel(
        c_fixed=_coefficient(c_fixed, device),
        c_kv=_coefficient(c_kv, device),
        c_compute=_coefficient(c_compute, device),
        label="target",
    )


def _active_param_count(model: ModelSpec) -> float:
    """Parameters that participate in a single token's forward pass.

    For a dense model this is every parameter. For an MoE only ``experts_per_token`` of
    ``num_experts`` expert blocks activate, so compute scales with the active fraction
    while memory residency does not.
    """
    total = model.param_bytes / max(_weight_dtype_bytes(model), 1)
    if not model.is_moe or model.num_experts is None or model.experts_per_token is None:
        return total
    # Attention and embeddings are dense; only the expert FFN stack is sparse. Estimate
    # the expert share from the architecture rather than assuming the whole model is MoE.
    expert_elems = (
        model.num_layers * model.num_experts * 3 * model.hidden_size * model.intermediate_size
    )
    dense_elems = max(total - expert_elems, 0.0)
    active_experts = expert_elems * (model.experts_per_token / model.num_experts)
    return dense_elems + active_experts


def _weight_dtype_bytes(model: ModelSpec) -> int:
    for width in (2, 1, 4):
        if model.param_bytes % width == 0:
            return width
    return 2  # pragma: no cover


def eagle_draft_step_model(
    model: ModelSpec, device: DeviceSpec, cfg: DeployConfig
) -> LinearStepModel:
    """Roofline coefficients for one EAGLE/EAGLE-3 draft forward pass.

    The head is one decoder layer plus the vocabulary projection, and it reuses the
    target's hidden states rather than re-running the stack. The vocabulary projection
    dominates: for Llama-3.1-8B it is 128256 x 4096 = 525M parameters against ~218M for a
    single decoder layer, so a draft pass is materially more expensive than "one layer of
    32" would suggest. This is why EAGLE's per-round draft cost is a meaningful fraction
    of a verify pass rather than a rounding error, and why ``k`` cannot be raised for free
    even at batch 1.
    """
    layer_elems = _single_layer_elems(model)
    vocab_elems = model.vocab_size * model.hidden_size
    head_elems = EAGLE_DRAFT_LAYERS * layer_elems + vocab_elems
    head_bytes = head_elems * dtype_bytes(cfg.dtype) / cfg.tp_size

    # The draft head keeps its own small KV cache, one layer deep.
    draft_kv_bytes = kv_bytes_per_token(model, cfg.kv_dtype, cfg.tp_size) / model.num_layers

    c_fixed = head_bytes / (device.hbm_bandwidth_bytes_s * HBM_WEIGHT_READ_EFFICIENCY)
    c_kv = draft_kv_bytes / (device.hbm_bandwidth_bytes_s * HBM_KV_READ_EFFICIENCY)
    c_compute = (2.0 * head_elems) / (
        peak_flops_for(device, cfg.dtype) * TENSOR_CORE_EFFICIENCY
    )

    return LinearStepModel(
        c_fixed=_coefficient(c_fixed, device),
        c_kv=_coefficient(c_kv, device),
        c_compute=_coefficient(c_compute, device),
        label="eagle-draft",
    )


def _single_layer_elems(model: ModelSpec) -> float:
    """Parameters in one decoder layer, used to size a draft head."""
    q = model.hidden_size * model.num_attn_heads * model.head_dim
    kv = 2 * model.hidden_size * model.num_kv_heads * model.head_dim
    o = model.num_attn_heads * model.head_dim * model.hidden_size
    mlp = 3 * model.hidden_size * model.intermediate_size
    return float(q + kv + o + mlp)


def ngram_draft_time(verify_time: Estimate) -> Estimate:
    """Draft cost for n-gram proposal: a CPU suffix lookup, so scheduling overhead only.

    Proportional to verify time because what is actually being charged is the extra
    scheduler round-trip, not GPU work.
    """
    return verify_time * NGRAM_DRAFT_COST_FRACTION


def rejection_sampler_time(num_candidate_tokens: int, device: DeviceSpec) -> Estimate:
    """Time for the rejection-sampling kernel over ``B*(k+1)`` candidate tokens.

    The term other tools in this space leave out entirely. It is genuinely small at batch
    1 and genuinely not small at batch 256 with k=5, where it runs over 1536 candidates
    each needing a vocabulary-sized comparison.

    Flagged in VALIDATION.md: this coefficient is derived, not calibrated against a
    measurement of that kernel in isolation, because no such measurement is published
    separately from total step time.
    """
    scale = 3.35e12 / max(device.hbm_bandwidth_bytes_s, 1.0)
    return Estimate.from_rel(
        REJECTION_SAMPLER_COST_PER_TOKEN_S * num_candidate_tokens / scale,
        0.40,
        Fidelity.ANALYTIC,
        Provenance.DERIVED,
    )


def per_step_overhead() -> Estimate:
    """Fixed scheduler, sampling and Python overhead per engine step.

    An engine property rather than a hardware one, taken from a published vLLM fit. It
    does not transfer across vLLM versions, which is why the replicated version is pinned.
    """
    return Estimate.from_rel(
        PER_STEP_OVERHEAD_S,
        0.20,
        Fidelity.INTERPOLATED,
        Provenance.THIRD_PARTY,
        sources=(CALIBRATION_SOURCE,),
    )
