"""Every magic constant in specsim, with the experiment or citation behind it.

The spec requires that no tuned number be scattered through the code. With no GPU of our
own (DECISIONS.md D-006), most of these cite a paper or vLLM's own source rather than a
measurement we made -- and where a constant is genuinely unfitted, it says so and carries
a wide interval instead of pretending to precision.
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
"""
