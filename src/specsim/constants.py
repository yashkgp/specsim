"""Every magic constant in specsim, with the experiment or citation behind it.

The spec requires that no tuned number be scattered through the code. These cite a paper,
a datasheet, or vLLM's own source rather than a measurement we made: specsim has profiled
one GPU, and it is an L40S, while everything below describes an H100 (DECISIONS.md D-014).
Where a constant is genuinely unfitted, it says so and carries a wide interval instead of
pretending to precision.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# vLLM engine defaults. Sourced from vLLM v0.27.1 defaults, not tuned by us.
# ---------------------------------------------------------------------------

VLLM_BLOCK_SIZE_TOKENS = 16
"""Tokens per KV block. vLLM's default ``--block-size``."""

NON_TORCH_OVERHEAD_BYTES = 1 << 30
"""Non-PyTorch GPU memory: CUDA context, NCCL buffers, cuBLAS workspace.

vLLM accounts for this separately from weights and activations and reports it at startup
as "non-torch memory". ~1 GiB is the figure typical single-node startup logs show. This is
an observed regularity from logs, not a measurement of ours.
"""

# ---------------------------------------------------------------------------
# Activation footprint. THE unfitted constant in the memory model.
# ---------------------------------------------------------------------------

ACTIVATION_BYTES_PER_TOKEN_PER_HIDDEN = 18.0
"""Live activation elements per token per hidden unit at peak, in units of dtype width.

Absorbs the intermediates a single forward step holds simultaneously: the QKV projection
output, the attention output, the residual stream, and the widest MLP intermediate (which
for Llama-style SwiGLU is ~3.5x hidden). The spec says to fit this empirically rather than
derive it. We cannot -- there is no GPU -- so it is an estimate from the architecture's
live-tensor count, and it carries ACTIVATION_REL_UNCERTAINTY below.

This is the memory model's declared soft spot. It is also why validation targets vLLM's
own reported available-KV-block count, which nets out this term, rather than the
activation figure in isolation.
"""

ACTIVATION_REL_UNCERTAINTY = 0.30
"""Relative half-width on the activation estimate: +/-30%.

Wide on purpose. An unfitted constant with a tight interval would be a false claim, and
this term propagates into the KV-block count, so the width shows up honestly wherever it
matters.
"""

# ---------------------------------------------------------------------------
# Compute/collective overlap.
# ---------------------------------------------------------------------------

COMPUTE_COLLECTIVE_OVERLAP_EFFICIENCY = 0.85
"""Fraction of collective time hidden behind compute when the two overlap.

The spec calls for calibrating this in week 5 against real runs. We have not calibrated
it -- see DECISIONS.md D-006 -- so it stays at the spec's own suggested default and is
listed in VALIDATION.md's "where specsim is wrong" as an uncalibrated parameter. It
matters most at high tp_size, where collectives are a large share of step time; treat
tp=8 predictions as correspondingly softer than tp=1.
"""

# ---------------------------------------------------------------------------
# Acceptance-profile uncertainty.
# ---------------------------------------------------------------------------

DEFAULT_DOMAIN_SPREAD_REL = 0.15
"""Relative half-width applied to a published acceptance point estimate.

From ``speedbench-domains`` in CITATIONS.md: SPEED-Bench reports a cross-domain mean
accepted length of 2.77 against 3.16 on code and 3.12 on math, so domain-to-domain spread
is roughly +/-15% of the mean. Cross-domain variation dominates sampling error at realistic
eval sizes, which is why this -- rather than a Wilson interval on an assumed n -- is the
default when raw per-position counts are unavailable.
"""

CI_Z_90 = 1.645
"""Two-sided 90% normal quantile. specsim reports 90% intervals throughout."""

UNLOCKED_CLOCK_CI_WIDENING = 1.5
"""Multiplier on interval width when a profile DB was collected without locked clocks.

Per spec section 3.2. Applies to contributed DBs whose metadata reports
``clocks_locked = 0``.

.. warning::
   **This value is almost certainly far too small, and is kept only because the spec
   names it.** Simulating a sweep with a slow thermal drift (a 0.4%-per-point random
   walk, :class:`specsim.profile.backend.FakeBackend` with ``correlated_noise=True``)
   drops 90% interval coverage to about 14%. Applying this 1.5x widening recovers only
   ~34%; restoring 90% needs a factor near 5.

   The 5 is model-dependent and is not asserted anywhere, but the direction is not in
   doubt, and it is pinned by
   ``test_unlocked_clock_widening_constant_is_not_sufficient_for_drift``. The operational
   consequence is the useful part: **lock the clocks**. Clock locking is a correctness
   requirement for the intervals, not merely a way to skip per-point thermal settling.
   A DB collected without it should be treated as giving point estimates only.
"""


# ---------------------------------------------------------------------------
# Achieved-fraction-of-peak efficiencies.
#
# specsim's cost model is a roofline decomposition derived from datasheet bandwidth and
# FLOPs plus the model architecture. Real kernels do not reach datasheet peak, so each
# term carries an efficiency factor.
#
# These three were calibrated against SpecDecode-Bench's published fitted step-time
# coefficients for Llama-3.1-8B on H100 (`specdecode-bench` in CITATIONS.md), which take
# the linear form
#
#     t_forward = c_fixed + c_kv * kv_tokens + c_compute * batched_tokens
#
# with c_kv = 3.926e-08, c_compute = 2.101e-05, c_fixed = 5.886e-03 seconds, fitted on
# instructcoder at batch sizes 1-64.
#
# Deriving each term from first principles and dividing gives the numbers below. They are
# reported in VALIDATION.md as a real result, because the KV term in particular lands
# within 0.4% of measurement with no fitting at all -- which is strong evidence the
# roofline decomposition is the right shape rather than a convenient one.
#
# IMPORTANT: calibrated on ONE (model, device, workload) point. Applying them to other
# hardware is extrapolation, and specsim marks it as such rather than pretending the
# calibration transfers.
#
# That used to be a principled hunch. It is now measured. The L40S sweep (D-019) puts
# HBM_KV_READ_EFFICIENCY at 0.764 against the 0.996 below, while HBM_WEIGHT_READ_EFFICIENCY
# goes the other way, 0.815 -> 0.920. The two terms move in OPPOSITE directions between
# these devices, so there is no scalar "device X is n% of an H100" correction to be had --
# which is why load_device() refuses uncalibrated hardware instead of scaling these.
# ---------------------------------------------------------------------------

HBM_KV_READ_EFFICIENCY = 0.996
"""Fraction of peak HBM bandwidth achieved reading the paged KV cache.

Essentially 1.0, and physically it should be: attention streams the KV cache in a fully
coalesced sequential read, which is the access pattern HBM is specified for. Derived
131072 B/token / 3.35 TB/s = 3.913e-08 s against a measured 3.926e-08 -- 0.35% apart.
"""

HBM_WEIGHT_READ_EFFICIENCY = 0.815
"""Fraction of peak HBM bandwidth achieved streaming model weights once per forward pass.

Lower than the KV term because weight loads cross kernel boundaries, hit multiple tensors
with different layouts, and interleave with compute. Derived 4.794 ms against a measured
5.886 ms fixed cost.
"""

TENSOR_CORE_EFFICIENCY = 0.773
"""Fraction of peak dense bf16 tensor-core throughput achieved on the token-linear term.

Derived 2 * 8.03e9 params / 989.4 TFLOPS = 1.623e-05 s per token against a measured
2.101e-05. A ~77% achieved MFU is typical for the moderate-arithmetic-intensity GEMMs a
decode-heavy step issues.
"""

EFFICIENCY_REL_UNCERTAINTY = 0.12
"""Relative half-width on each efficiency factor.

Calibrated at a single point, so the honest interval has to cover the variation across
kernel implementations, dtypes and model shapes that the single point cannot speak to.
"""

EAGLE_DRAFT_LAYERS = 1
"""Transformer layers in an EAGLE/EAGLE-3 draft head.

EAGLE reuses the target's hidden states and adds one lightweight decoder layer plus the
vocabulary projection. The vocab projection dominates the head's weight bytes for
large-vocab models, which is why the draft pass is not nearly as cheap as "one layer"
suggests.
"""

NGRAM_DRAFT_COST_FRACTION = 0.006
"""Draft cost of n-gram proposal as a fraction of one target forward pass.

n-gram proposal is a CPU-side suffix lookup with no GPU work, so its cost is scheduling
overhead rather than compute. SpecDecode-Bench model it as 0.5875% of verify time; this
rounds that, and the term is small enough that its uncertainty never drives a decision.
"""

REJECTION_SAMPLER_COST_PER_TOKEN_S = 1.6e-07
"""Wall time per candidate token in the rejection-sampling kernel.

The term other tools omit. It scales with B*(k+1) candidate tokens and the vocabulary,
and at large batch with large k it is not negligible. Estimated from the vocabulary-sized
gather and comparison each candidate requires at H100 bandwidth; carries the same
uncertainty as the other derived terms and is flagged in VALIDATION.md as unvalidated
against a direct measurement of that kernel alone.
"""

PER_STEP_OVERHEAD_S = 1.21e-03
"""Fixed per-step scheduler, sampling and Python overhead.

SpecDecode-Bench fit 1.20683946e-03 s per step for vLLM on H100. This is a property of
the engine rather than the hardware, so it transfers across models more readily than the
bandwidth terms do, but it does not transfer across vLLM versions.
"""


# ---------------------------------------------------------------------------
# Collectives. NOT calibrated against measurement -- see VALIDATION.md.
# ---------------------------------------------------------------------------

NVLINK_ALLREDUCE_LATENCY_S = 6.0e-06
"""Fixed cost of one small all-reduce inside an NVLink domain.

The spec is emphatic that spec-sheet bandwidth must not be used for collectives and that
``alpha + beta*n`` should be *measured* per tp_size. We have no cluster to measure on, so
this is a plausible published figure for NCCL on NVLink rather than a fit, and it is
listed in VALIDATION.md as uncalibrated.

It matters most exactly where it is least verified: at batch 1 on a deep model, a forward
pass issues two all-reduces per layer, so a 70B model at tp=4 pays 160 latencies -- close
to a millisecond of pure synchronisation, on a step that is only a few milliseconds long.
"""

PCIE_ALLREDUCE_LATENCY_S = 2.0e-05
"""Same, for tensor parallelism over PCIe with no NVLink. Roughly 3x the NVLink latency."""

NVLINK_ALLREDUCE_BW_EFFICIENCY = 0.75
"""Fraction of per-GPU unidirectional link bandwidth a ring all-reduce achieves."""

PCIE_ALLREDUCE_BW_EFFICIENCY = 0.60
"""Same for PCIe, which has less headroom and more protocol overhead."""

ALLREDUCES_PER_LAYER = 2
"""Tensor-parallel all-reduces per transformer layer: one after attention output
projection, one after the MLP down projection. Megatron-style column-then-row sharding.
"""
