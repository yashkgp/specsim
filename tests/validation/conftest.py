"""Shared fixtures for validation against third-party published data."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from specsim.validate.fetch import (
    TRACE_DATASETS,
    FetchUnavailableError,
    fetch_acceptance_trace,
)
from specsim.validate.traces import TraceStats, load_trace_stats

GOLDEN_DIR = Path(__file__).parents[2] / "src" / "specsim" / "validate" / "golden"


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--golden", type=Path, default=GOLDEN_DIR)


@pytest.fixture(scope="session")
def golden(pytestconfig: pytest.Config) -> dict[str, Any]:
    with (pytestconfig.getoption("--golden") / "acceptance.yaml").open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data


@pytest.fixture(scope="session")
def golden_speedup(pytestconfig: pytest.Config) -> dict[str, Any]:
    with (pytestconfig.getoption("--golden") / "speedup.yaml").open() as fh:
        data: dict[str, Any] = yaml.safe_load(fh)
    return data


@pytest.fixture(scope="session")
def traces() -> dict[tuple[str, str], TraceStats]:
    """Every (dataset, proposer) trace, fetched once per session.

    Skips rather than fails when the data cannot be retrieved: these traces are
    third-party and not vendored (DECISIONS.md D-004), so an offline CI run should still
    report green on everything that does not need them.
    """
    out: dict[tuple[str, str], TraceStats] = {}
    for dataset in TRACE_DATASETS:
        try:
            path = fetch_acceptance_trace(dataset)
        except FetchUnavailableError as exc:
            pytest.skip(f"third-party traces unavailable: {exc}")
        for proposer in ("eagle", "ngram"):
            out[dataset, proposer] = load_trace_stats(path, proposer)
    return out
