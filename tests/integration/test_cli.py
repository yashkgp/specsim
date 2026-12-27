"""Public CLI paths that should work from a fresh checkout or wheel."""

from pathlib import Path
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from specsim.cli import main
from specsim.profile.db import bundled_profile_dbs

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


def test_replay_reproduces_both_fits_on_the_same_holdout() -> None:
    path = next(p for p in bundled_profile_dbs() if p.name.startswith("l40s-"))
    before = path.read_bytes()
    with patch("specsim.cli.fetch_acceptance_trace", side_effect=AssertionError):
        result = CliRunner().invoke(main, ["replay"])
    assert result.exit_code == 0, result.output
    assert "l40s" in result.output
    assert "Original fit (30 points)" in result.output
    assert "held out n=9  MAPE=2.00%" in result.output
    assert "16.669 ms" in result.output
    assert "Screened fit (29 points)" in result.output
    assert "held out n=9  MAPE=1.61%" in result.output
    assert path.read_bytes() == before


@pytest.mark.parametrize("command", ["curve", "advise"])
def test_uncalibrated_device_is_refused_before_fetching_traces(command: str) -> None:
    with patch("specsim.cli.fetch_acceptance_trace", side_effect=AssertionError):
        result = CliRunner().invoke(main, [command, "--device", "l40s", "--model", MODEL])
    assert result.exit_code == 2, result.output
    assert "no calibrated operator model" in result.output
    assert "--allow-analytic" in result.output


def test_validate_passes_absolute_golden_directory(tmp_path: Path) -> None:
    with patch("subprocess.call", return_value=0) as run:
        result = CliRunner().invoke(main, ["validate", "--golden", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert run.call_args.args[0][-2:] == ["--golden", str(tmp_path.resolve())]


def test_advise_cannot_reuse_an_eagle_profile_for_ngram() -> None:
    with patch("specsim.cli.fetch_acceptance_trace", side_effect=AssertionError):
        result = CliRunner().invoke(main, [
            "advise", "--model", MODEL, "--device", "h100_sxm",
            "--proposers", "off,eagle3,ngram",
        ])
    assert result.exit_code == 2
    assert "one speculative proposer" in result.output


@pytest.mark.parametrize("command", ["curve", "advise"])
def test_model_typo_lists_supported_models(command: str) -> None:
    result = CliRunner().invoke(main, [command, "--model", "unknown", "--device", "h100_sxm"])
    assert result.exit_code == 1
    assert MODEL in result.output
