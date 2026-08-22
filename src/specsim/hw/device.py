"""Device spec loading.

Device YAMLs are datasheet values only. They set roofline ceilings, memory capacity and
interconnect bandwidth; they never supply a kernel time. Kernel times come from a
ProfileDB keyed on the device name, and when no such DB exists specsim refuses rather
than falling back to these numbers silently -- see :mod:`specsim.cost`.
"""

from __future__ import annotations

import functools
from pathlib import Path

import yaml

from specsim.types import DeviceSpec

_DEVICE_DIR = Path(__file__).parent / "devices"


class UnknownDeviceError(LookupError):
    """Raised when a device name has no YAML. Lists what is available."""


@functools.cache
def available_devices() -> tuple[str, ...]:
    """Names of every device specsim knows the hardware parameters for.

    Knowing a device's *parameters* is not the same as having *profiled* it. Most of
    these have no operator table, and `advise` refuses on them absent
    ``--allow-analytic``.
    """
    return tuple(sorted(p.stem for p in _DEVICE_DIR.glob("*.yaml")))


@functools.cache
def load_device(name: str) -> DeviceSpec:
    """Load a device by name, e.g. ``h100_sxm``."""
    path = _DEVICE_DIR / f"{name}.yaml"
    if not path.is_file():
        raise UnknownDeviceError(
            f"unknown device {name!r}. Available: {', '.join(available_devices())}"
        )
    with path.open() as fh:
        raw = yaml.safe_load(fh)

    missing = {
        "name",
        "sm_count",
        "hbm_capacity_bytes",
        "hbm_bandwidth_bytes_s",
        "l2_bytes",
        "peak_flops",
        "nvlink_domain_size",
        "nvlink_bw_bytes_s",
        "pcie_bw_bytes_s",
        "hourly_cost_usd",
    } - raw.keys()
    if missing:
        raise ValueError(f"{path}: missing required fields {sorted(missing)}")

    if raw["name"] != name:
        raise ValueError(f"{path}: declares name={raw['name']!r} but filename says {name!r}")

    return DeviceSpec(
        name=raw["name"],
        sm_count=int(raw["sm_count"]),
        hbm_capacity_bytes=int(raw["hbm_capacity_bytes"]),
        hbm_bandwidth_bytes_s=float(raw["hbm_bandwidth_bytes_s"]),
        l2_bytes=int(raw["l2_bytes"]),
        peak_flops={k: float(v) for k, v in raw["peak_flops"].items()},
        nvlink_domain_size=int(raw["nvlink_domain_size"]),
        nvlink_bw_bytes_s=float(raw["nvlink_bw_bytes_s"]),
        pcie_bw_bytes_s=float(raw["pcie_bw_bytes_s"]),
        hourly_cost_usd=float(raw["hourly_cost_usd"]),
        sources=tuple(raw.get("sources", ())),
    )


def dtype_bytes(dtype: str) -> int:
    """Bytes per element for a dtype name as vLLM spells it."""
    table = {
        "bf16": 2,
        "fp16": 2,
        "float16": 2,
        "bfloat16": 2,
        "fp8": 1,
        "fp8_e4m3": 1,
        "fp8_e5m2": 1,
        "int8": 1,
        "fp32": 4,
        "float32": 4,
    }
    try:
        return table[dtype]
    except KeyError:
        raise ValueError(
            f"unknown dtype {dtype!r}; known: {', '.join(sorted(table))}"
        ) from None


def peak_flops_for(device: DeviceSpec, dtype: str) -> float:
    """Dense tensor-core peak for ``dtype`` on ``device``.

    Raises rather than substituting a nearby dtype. Asking for fp8 on an A100 is a real
    configuration error -- the hardware has no fp8 tensor cores -- and quietly answering
    with the bf16 ceiling would make an impossible config look merely slow.
    """
    key = {"float16": "fp16", "bfloat16": "bf16", "fp8_e4m3": "fp8", "fp8_e5m2": "fp8"}.get(
        dtype, dtype
    )
    if key not in device.peak_flops:
        raise ValueError(
            f"{device.name} has no {dtype} tensor-core path "
            f"(known: {', '.join(sorted(device.peak_flops))})"
        )
    return device.peak_flops[key]
