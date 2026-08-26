"""Core value types for specsim.

Two rules are enforced here rather than by convention:

1. **No bare floats in user-facing output.** Every time or throughput quantity is an
   :class:`Estimate` carrying a 90% interval. If a quantity cannot be given an interval,
   it may not be printed as a prediction.
2. **Every number says where it came from.** :class:`Fidelity` records *how* it was
   derived; :class:`Provenance` records *whose measurement* backs it. Fidelity alone
   would be misleading -- an ``INTERPOLATED`` estimate fitted to someone else's published
   H100 numbers is not the same claim as one fitted to our own profiling run. specsim has
   measured exactly one device itself, and it is not the H100 whose operator model ships
   in :mod:`specsim.constants` (DECISIONS.md D-014), so the two axes disagree constantly
   and are meant to.

CI propagation treats component errors as independent: half-widths combine in
quadrature for sums, scale linearly for scalar products, and combine in relative
quadrature for ratios. This is an approximation -- operator times within one step are
positively correlated, so sums are, if anything, over-tight. It is recorded as such in
DECISIONS.md D-002 and is not presented as rigorous.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Self


class Fidelity(IntEnum):
    """How a cost estimate was derived. Ordered worst-case-last, so ``max()`` composes."""

    MEASURED = 0
    """Exact profiled point -- the key was in the table."""

    INTERPOLATED = 1
    """Between measured points, within the profiled envelope."""

    EXTRAPOLATED = 2
    """Outside the measured range. Always warned about in output."""

    ANALYTIC = 3
    """Closed-form roofline only. Low confidence; requires ``--allow-analytic``."""


class Provenance(IntEnum):
    """Whose measurement backs a number. Ordered weakest-last, so ``max()`` composes."""

    SELF_MEASURED = 0
    """Profiled on our own hardware.

    One device so far: the L40S sweep in ``specsim/validate/self_measured/``, listed by
    ``specsim info``. No shipped coefficient carries this tag yet -- the sweep validated
    the *shape* of the step model on hardware it was never fitted to (2.00% held-out
    MAPE), not the H100 constants it is fitted to.
    """

    THIRD_PARTY = 1
    """Fitted to a published third-party measurement. Requires a citation in CITATIONS.md."""

    VENDOR_SPEC = 2
    """Datasheet peak numbers. Never on its own a latency prediction."""

    DERIVED = 3
    """Closed-form from the above, with no measurement of its own."""


def _quad(a: float, b: float) -> float:
    """Combine two independent half-widths."""
    return math.sqrt(a * a + b * b)


@dataclass(frozen=True)
class Estimate:
    """A quantity with a 90% confidence interval and full provenance.

    The interval is stored as absolute bounds rather than a half-width because several
    of our sources are genuinely asymmetric -- Wilson score intervals on acceptance
    probabilities near 1.0 are the motivating case -- and symmetrising them early
    throws away the asymmetry we specifically want to report.
    """

    mean: float
    lo: float
    hi: float
    fidelity: Fidelity
    provenance: Provenance
    sources: tuple[str, ...] = field(default_factory=tuple)
    """Citation keys into CITATIONS.md. Empty only for exact/derived-from-nothing values."""

    def __post_init__(self) -> None:
        if not (self.lo <= self.mean <= self.hi):
            raise ValueError(
                f"Estimate bounds must satisfy lo <= mean <= hi, "
                f"got lo={self.lo!r} mean={self.mean!r} hi={self.hi!r}"
            )
        if self.provenance is Provenance.THIRD_PARTY and not self.sources:
            raise ValueError("THIRD_PARTY estimates must carry at least one citation key")

    # -- constructors --------------------------------------------------------------

    @classmethod
    def exact(cls, value: float, *, sources: tuple[str, ...] = ()) -> Self:
        """A quantity known exactly -- closed-form byte counts, token counts, and the like.

        Tagged ``MEASURED``/``DERIVED``: there is no interval because there is no
        estimation, not because we failed to compute one.
        """
        return cls(
            mean=value,
            lo=value,
            hi=value,
            fidelity=Fidelity.MEASURED,
            provenance=Provenance.DERIVED,
            sources=sources,
        )

    @classmethod
    def from_mean_std(
        cls,
        mean: float,
        std: float,
        fidelity: Fidelity,
        provenance: Provenance,
        *,
        sources: tuple[str, ...] = (),
        z: float = 1.645,
    ) -> Self:
        """Build a symmetric interval from a mean and a standard deviation.

        ``z=1.645`` is the two-sided 90% normal quantile, matching the interval
        convention used everywhere in specsim.
        """
        if std < 0:
            raise ValueError(f"std must be non-negative, got {std!r}")
        half = z * std
        return cls(
            mean=mean,
            lo=mean - half,
            hi=mean + half,
            fidelity=fidelity,
            provenance=provenance,
            sources=sources,
        )

    @classmethod
    def from_rel(
        cls,
        mean: float,
        rel_half_width: float,
        fidelity: Fidelity,
        provenance: Provenance,
        *,
        sources: tuple[str, ...] = (),
    ) -> Self:
        """Build an interval from a mean and a *relative* half-width (e.g. 0.10 for +/-10%).

        This is the natural form for interpolation residuals, which we hold as
        percentages of the interpolated value.
        """
        if rel_half_width < 0:
            raise ValueError(f"rel_half_width must be non-negative, got {rel_half_width!r}")
        half = abs(mean) * rel_half_width
        return cls(
            mean=mean,
            lo=mean - half,
            hi=mean + half,
            fidelity=fidelity,
            provenance=provenance,
            sources=sources,
        )

    # -- properties ---------------------------------------------------------------

    @property
    def lo_half_width(self) -> float:
        return self.mean - self.lo

    @property
    def hi_half_width(self) -> float:
        return self.hi - self.mean

    @property
    def rel_width(self) -> float:
        """Full interval width as a fraction of the mean."""
        return (self.hi - self.lo) / max(abs(self.mean), 1e-9)

    @property
    def is_trustworthy(self) -> bool:
        """Whether this number may be printed without a LOW CONFIDENCE stamp.

        Analytic-tier or vendor-spec-backed numbers never qualify: a roofline bound
        computed from datasheet peak FLOPs is a bound, not a prediction.
        """
        return (
            self.fidelity <= Fidelity.INTERPOLATED
            and self.provenance <= Provenance.THIRD_PARTY
        )

    # -- arithmetic ---------------------------------------------------------------

    def __add__(self, other: Estimate | float | int) -> Estimate:
        if isinstance(other, int | float):
            return Estimate(
                mean=self.mean + other,
                lo=self.lo + other,
                hi=self.hi + other,
                fidelity=self.fidelity,
                provenance=self.provenance,
                sources=self.sources,
            )
        mean = self.mean + other.mean
        return Estimate(
            mean=mean,
            lo=mean - _quad(self.lo_half_width, other.lo_half_width),
            hi=mean + _quad(self.hi_half_width, other.hi_half_width),
            fidelity=max(self.fidelity, other.fidelity),
            provenance=max(self.provenance, other.provenance),
            sources=_merge_sources(self.sources, other.sources),
        )

    __radd__ = __add__

    def __mul__(self, k: float | int) -> Estimate:
        """Scale by a known constant. Half-widths scale linearly -- no new uncertainty."""
        if not isinstance(k, int | float):
            return NotImplemented
        mean = self.mean * k
        lo_hw = self.lo_half_width * abs(k)
        hi_hw = self.hi_half_width * abs(k)
        if k < 0:
            lo_hw, hi_hw = hi_hw, lo_hw
        return Estimate(
            mean=mean,
            lo=mean - lo_hw,
            hi=mean + hi_hw,
            fidelity=self.fidelity,
            provenance=self.provenance,
            sources=self.sources,
        )

    __rmul__ = __mul__

    def __truediv__(self, other: Estimate | float | int) -> Estimate:
        """Divide, combining *relative* half-widths in quadrature.

        The motivating case is ``TPOT = T_round / E[tokens]``, where both numerator and
        denominator are uncertain and the denominator's uncertainty matters as much as
        the numerator's.
        """
        if isinstance(other, int | float):
            if other == 0:
                raise ZeroDivisionError("cannot divide an Estimate by zero")
            return self * (1.0 / other)
        if other.mean == 0:
            raise ZeroDivisionError("cannot divide by an Estimate with zero mean")

        mean = self.mean / other.mean
        self_rel_lo = self.lo_half_width / max(abs(self.mean), 1e-9)
        self_rel_hi = self.hi_half_width / max(abs(self.mean), 1e-9)
        # A larger denominator makes the ratio smaller, so the denominator's *upper*
        # uncertainty feeds the ratio's *lower* bound. Crossing these is a real bug
        # that a symmetric-interval implementation would hide.
        other_rel_lo = other.hi_half_width / abs(other.mean)
        other_rel_hi = other.lo_half_width / abs(other.mean)
        return Estimate(
            mean=mean,
            lo=mean - abs(mean) * _quad(self_rel_lo, other_rel_lo),
            hi=mean + abs(mean) * _quad(self_rel_hi, other_rel_hi),
            fidelity=max(self.fidelity, other.fidelity),
            provenance=max(self.provenance, other.provenance),
            sources=_merge_sources(self.sources, other.sources),
        )

    # -- formatting ---------------------------------------------------------------

    def format(self, unit: str = "", precision: int = 1) -> str:
        """Render as ``mean +/- half-width unit``, or ``mean unit`` when exact.

        Asymmetric intervals render as ``mean +hi/-lo`` so the asymmetry survives to
        the terminal rather than being averaged away at the last moment.
        """
        suffix = f" {unit}" if unit else ""
        lo_hw, hi_hw = self.lo_half_width, self.hi_half_width
        if lo_hw == 0 and hi_hw == 0:
            return f"{self.mean:.{precision}f}{suffix}"
        if math.isclose(lo_hw, hi_hw, rel_tol=0.02):
            return f"{self.mean:.{precision}f} ± {hi_hw:.{precision}f}{suffix}"
        return f"{self.mean:.{precision}f} +{hi_hw:.{precision}f}/-{lo_hw:.{precision}f}{suffix}"

    def __str__(self) -> str:
        return self.format()


def _merge_sources(a: tuple[str, ...], b: tuple[str, ...]) -> tuple[str, ...]:
    """Union of citation keys, order-stable so output is deterministic."""
    seen: dict[str, None] = {}
    for key in (*a, *b):
        seen[key] = None
    return tuple(seen)


def sum_estimates(items: list[Estimate]) -> Estimate:
    """Sum a list of estimates, propagating intervals in quadrature.

    Returns an exact zero for an empty list -- a step that schedules no operators
    genuinely takes no time, and that is not an estimate with uncertainty.
    """
    if not items:
        return Estimate.exact(0.0)
    total = items[0]
    for item in items[1:]:
        total = total + item
    return total


# =============================================================================
# Hardware, model, and deployment descriptors
# =============================================================================


@dataclass(frozen=True)
class DeviceSpec:
    """A single accelerator. All fields are datasheet values -- ``VENDOR_SPEC`` tier.

    Nothing here is a latency prediction. These numbers set roofline ceilings and
    memory capacity; actual kernel times come from a ProfileDB keyed on this device's
    :attr:`name`.
    """

    name: str
    sm_count: int
    hbm_capacity_bytes: int
    hbm_bandwidth_bytes_s: float
    l2_bytes: int
    peak_flops: dict[str, float]
    nvlink_domain_size: int
    """GPUs reachable over NVLink: 8 on an HGX baseboard, 1 for a PCIe card."""
    nvlink_bw_bytes_s: float
    pcie_bw_bytes_s: float
    hourly_cost_usd: float
    """Street rental price, for $/M-token. User-overridable -- see DECISIONS.md D-009."""
    sources: tuple[str, ...] = field(default_factory=tuple)

    def max_tp_size(self, gpus: int) -> int:
        """Largest tensor-parallel degree worth considering on ``gpus`` of this device.

        V1 is single-node and does not model cross-NVLink-domain tensor parallelism,
        so TP is capped at the NVLink domain size. Going wider is not merely slower,
        it is a regime we have no data for.
        """
        return min(gpus, self.nvlink_domain_size)


@dataclass(frozen=True)
class ModelSpec:
    """Architecture of a target model, as needed for cost and memory modelling."""

    hf_id: str
    num_layers: int
    hidden_size: int
    intermediate_size: int
    num_attn_heads: int
    num_kv_heads: int
    head_dim: int
    vocab_size: int
    is_moe: bool
    num_experts: int | None
    experts_per_token: int | None
    attn_kind: str
    """One of ``mha``, ``gqa``, ``mqa``, ``mla``."""
    param_bytes: int
    kv_lora_rank: int | None = None
    """MLA compressed-latent dimension. Required when ``attn_kind == "mla"``."""
    qk_rope_head_dim: int | None = None
    """MLA per-token RoPE dimension, cached alongside the latent."""

    VALID_ATTN_KINDS = ("mha", "gqa", "mqa", "mla")

    def __post_init__(self) -> None:
        if self.attn_kind not in self.VALID_ATTN_KINDS:
            raise ValueError(
                f"attn_kind must be one of {self.VALID_ATTN_KINDS}, got {self.attn_kind!r}"
            )
        if self.attn_kind == "mla" and self.kv_lora_rank is None:
            # Falling back to num_kv_heads * head_dim here would overstate DeepSeek-V3's
            # KV cache by more than an order of magnitude and silently poison every
            # memory-pruned config. Refuse instead.
            raise ValueError(
                f"{self.hf_id}: attn_kind='mla' requires kv_lora_rank "
                "(the compressed latent dim), otherwise KV-cache size is wildly wrong"
            )
        if self.is_moe and (self.num_experts is None or self.experts_per_token is None):
            raise ValueError(
                f"{self.hf_id}: is_moe=True requires num_experts and experts_per_token"
            )

    @property
    def gqa_ratio(self) -> int:
        """Query heads per KV head. 1 for MHA, ``num_attn_heads`` for MQA."""
        return self.num_attn_heads // self.num_kv_heads


@dataclass(frozen=True)
class DeployConfig:
    """One candidate vLLM deployment -- a single point in the search space."""

    tp_size: int
    max_num_seqs: int
    max_num_batched_tokens: int
    dtype: str
    kv_dtype: str
    gpu_memory_utilization: float
    enable_prefix_caching: bool
    proposer: str
    """One of ``off``, ``ngram``, ``eagle3``, ``mtp``, ``draft``."""
    num_speculative_tokens: int
    """``k``. Must be 0 when ``proposer == "off"``."""
    draft_model: str | None = None

    VALID_PROPOSERS = ("off", "ngram", "eagle3", "mtp", "draft")

    def __post_init__(self) -> None:
        if self.proposer not in self.VALID_PROPOSERS:
            raise ValueError(
                f"proposer must be one of {self.VALID_PROPOSERS}, got {self.proposer!r}"
            )
        if self.proposer == "off" and self.num_speculative_tokens != 0:
            raise ValueError("num_speculative_tokens must be 0 when proposer='off'")
        if self.proposer != "off" and self.num_speculative_tokens < 1:
            raise ValueError(
                f"proposer={self.proposer!r} requires num_speculative_tokens >= 1"
            )
        if self.proposer == "draft" and not self.draft_model:
            raise ValueError("proposer='draft' requires draft_model")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {self.gpu_memory_utilization!r}"
            )

    @property
    def spec_decode_enabled(self) -> bool:
        return self.proposer != "off"

    @property
    def tokens_per_seq_per_step(self) -> int:
        """Tokens a decoding sequence contributes to a step: ``k+1`` when verifying."""
        return self.num_speculative_tokens + 1


@dataclass(frozen=True)
class SLO:
    """Latency targets. ``None`` means unconstrained on that axis."""

    ttft_ms_p90: float | None = None
    tpot_ms_p90: float | None = None
    e2e_ms_p90: float | None = None

    @property
    def is_empty(self) -> bool:
        return (
            self.ttft_ms_p90 is None
            and self.tpot_ms_p90 is None
            and self.e2e_ms_p90 is None
        )
