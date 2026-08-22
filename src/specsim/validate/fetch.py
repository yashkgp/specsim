"""Run-time fetch of third-party validation data.

SpecDecode-Bench's acceptance traces are exactly the ground truth specsim needs, and
**that repository carries no LICENSE file**, so its contents are all rights reserved and
cannot be redistributed inside this Apache-2.0 repo. See DECISIONS.md D-004.

So they are fetched on demand into a user-level cache and never committed. ``validate/
golden/`` holds only the expected values we assert against, with citations -- numbers,
not copies. Everything here degrades cleanly when offline: validation that needs the
traces skips, and the rest of the suite still runs.
"""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

SPECDECODE_BENCH_RAW = (
    "https://raw.githubusercontent.com/SpecDecode-Bench/simulator/main/data/llama3.1-8B"
)

TRACE_DATASETS = ("gsm8k", "sharegpt", "cnn", "instructcoder")
"""The four workloads SpecDecode-Bench published Llama-3.1-8B traces for."""


class FetchUnavailableError(RuntimeError):
    """Raised when third-party data cannot be retrieved. Callers should skip, not fail."""


def cache_dir() -> Path:
    """Where fetched third-party data lives. Override with ``SPECSIM_CACHE``."""
    root = os.environ.get("SPECSIM_CACHE")
    path = Path(root) if root else Path.home() / ".specsim" / "cache"
    path.mkdir(parents=True, exist_ok=True)
    return path


def trace_path(dataset: str) -> Path:
    return cache_dir() / f"specdecode_bench_{dataset}.jsonl"


def fetch_acceptance_trace(dataset: str, *, timeout: float = 30.0) -> Path:
    """Fetch one SpecDecode-Bench acceptance trace, returning the cached path.

    Raises :class:`FetchUnavailableError` rather than a bare network error so callers can
    distinguish "no network" (skip) from "the data is wrong" (fail).
    """
    if dataset not in TRACE_DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; known: {TRACE_DATASETS}")

    dest = trace_path(dataset)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    url = f"{SPECDECODE_BENCH_RAW}/combined_{dataset}.jsonl"
    tmp = dest.with_suffix(".partial")
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:  # noqa: S310
            if resp.status != 200:
                raise FetchUnavailableError(f"{url} returned HTTP {resp.status}")
            tmp.write_bytes(resp.read())
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        tmp.unlink(missing_ok=True)
        raise FetchUnavailableError(
            f"could not fetch {url}: {exc}. Validation against third-party traces needs "
            "network access; the rest of the suite does not."
        ) from exc

    tmp.replace(dest)
    return dest


def have_cached_traces() -> bool:
    """Whether every trace is already cached, so validation can run offline."""
    return all(trace_path(d).is_file() for d in TRACE_DATASETS)
