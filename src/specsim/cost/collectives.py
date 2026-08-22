"""Tensor-parallel collective costs, as ``alpha + beta * n``.

The spec is explicit that collectives must be *measured* per ``tp_size`` rather than
derived from spec-sheet bandwidth. We have no multi-GPU node to measure on, so this module
does the thing the spec warns against and says so loudly: the coefficients are plausible
published NCCL figures, not a fit, and they are listed in VALIDATION.md as the least
trustworthy numbers specsim carries.

Why include them at all, given that
-----------------------------------
Because omitting them is worse. A forward pass issues ``2 * num_layers`` all-reduces, and
at batch 1 those are latency-bound rather than bandwidth-bound: a 70B model at tp=4 pays
160 all-reduce latencies, on the order of a millisecond, against a step time of a few
milliseconds. Leaving that out does not make the model neutral, it makes every tp>1
prediction optimistic in a way that grows with depth.

The saving grace for *ranking*, which is what specsim optimises: this cost lands on both
the baseline step and the verification step, so it largely cancels in a speedup ratio. It
does not cancel in absolute TPOT, and it does not cancel when comparing tp=1 against
tp=8 -- so treat the tp axis of any recommendation as softer than the rest.
"""

from __future__ import annotations

from specsim.constants import (
    ALLREDUCES_PER_LAYER,
    COMPUTE_COLLECTIVE_OVERLAP_EFFICIENCY,
    NVLINK_ALLREDUCE_BW_EFFICIENCY,
    NVLINK_ALLREDUCE_LATENCY_S,
    PCIE_ALLREDUCE_BW_EFFICIENCY,
    PCIE_ALLREDUCE_LATENCY_S,
)
from specsim.hw.device import dtype_bytes
from specsim.types import DeviceSpec, Estimate, Fidelity, ModelSpec, Provenance

COLLECTIVE_REL_UNCERTAINTY = 0.50
"""Half-width of 50% on every collective estimate.

Deliberately the widest interval in specsim. These coefficients are uncalibrated, and a
narrow interval on an uncalibrated number is a false claim.
"""


def _link_params(device: DeviceSpec, tp_size: int) -> tuple[float, float]:
    """``(latency_seconds, effective_bytes_per_second)`` for the interconnect in use."""
    if tp_size <= device.nvlink_domain_size and device.nvlink_bw_bytes_s > 0:
        return (
            NVLINK_ALLREDUCE_LATENCY_S,
            device.nvlink_bw_bytes_s * NVLINK_ALLREDUCE_BW_EFFICIENCY,
        )
    return (
        PCIE_ALLREDUCE_LATENCY_S,
        device.pcie_bw_bytes_s * PCIE_ALLREDUCE_BW_EFFICIENCY,
    )


def all_reduce_time(nbytes: int, tp_size: int, device: DeviceSpec) -> Estimate:
    """Time for one all-reduce of ``nbytes`` across ``tp_size`` ranks.

    Ring all-reduce moves ``2 * (tp-1) / tp`` times the payload per rank, which approaches
    ``2n`` for large ``tp`` and is exactly 0 for ``tp = 1``.
    """
    if tp_size < 1:
        raise ValueError(f"tp_size must be >= 1, got {tp_size}")
    if tp_size == 1:
        return Estimate.exact(0.0)

    latency, bandwidth = _link_params(device, tp_size)
    moved = 2.0 * (tp_size - 1) / tp_size * nbytes
    seconds = latency + moved / max(bandwidth, 1.0)
    return Estimate.from_rel(
        seconds,
        COLLECTIVE_REL_UNCERTAINTY,
        Fidelity.ANALYTIC,
        Provenance.DERIVED,
    )


def forward_pass_collective_time(
    model: ModelSpec,
    device: DeviceSpec,
    tp_size: int,
    num_batched_tokens: int,
    dtype: str,
    *,
    num_layers: int | None = None,
) -> Estimate:
    """Total collective time for one forward pass, after compute overlap.

    ``num_layers`` overrides the model depth, so a one-layer draft head can be costed with
    the same function rather than a parallel code path.

    The overlap factor is the spec's own uncalibrated 0.85 default. It is applied to the
    whole collective total, which is a simplification: latency-bound small collectives
    overlap far less well than bandwidth-bound large ones, so this understates cost at
    small batch and overstates it at large batch.
    """
    if tp_size == 1:
        return Estimate.exact(0.0)

    layers = model.num_layers if num_layers is None else num_layers
    payload = num_batched_tokens * model.hidden_size * dtype_bytes(dtype)
    per_reduce = all_reduce_time(payload, tp_size, device)
    total = per_reduce * float(layers * ALLREDUCES_PER_LAYER)
    # Only the un-overlapped fraction lands on the critical path.
    exposed_fraction = 1.0 - COMPUTE_COLLECTIVE_OVERLAP_EFFICIENCY
    return total * exposed_fraction
