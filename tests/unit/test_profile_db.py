"""ProfileDB round-trips, versioning, and resume behaviour."""

from __future__ import annotations

import sqlite3

import pytest

from specsim.profile.db import ProfileDB, SchemaVersionError, StepSample
from specsim.spec_decode.acceptance import CIMethod


def _run(db: ProfileDB, **overrides: object) -> int:
    kwargs: dict[str, object] = {
        "started_utc": "2026-08-24T12:00:00Z",
        "device": "h100_sxm",
        "model_hf_id": "meta-llama/Llama-3.1-8B-Instruct",
        "vllm_version": "0.27.1",
        "specsim_version": "0.1.0.dev0",
        "clocks_locked": True,
        "gpu_name": "NVIDIA H100 80GB HBM3",
    }
    kwargs.update(overrides)
    return db.start_run(**kwargs)  # type: ignore[arg-type]


def test_run_and_step_sample_round_trip(tmp_path):
    path = tmp_path / "p.sqlite"
    with ProfileDB.open(path) as db:
        run_id = _run(db)
        db.add_step_sample(
            run_id,
            StepSample(
                kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=32,
                kv_tokens=16384, n_steps=64, median_s=0.0071, p10_s=0.0070,
                p90_s=0.0073, predicted_s=0.0069,
            ),
        )
    with ProfileDB.open(path) as db:
        runs = db.runs()
        assert len(runs) == 1
        assert runs[0].gpu_name == "NVIDIA H100 80GB HBM3"
        assert runs[0].clocks_locked is True

        samples = db.step_samples(runs[0].run_id)
        assert len(samples) == 1
        assert samples[0].batched_tokens == 32
        assert samples[0].predicted_s == pytest.approx(0.0069)


def test_samples_are_durable_without_explicit_commit(tmp_path):
    """A sweep killed mid-run must keep what it paid for."""
    path = tmp_path / "p.sqlite"
    with ProfileDB.open(path) as db:
        run_id = _run(db)
        db.add_step_sample(
            run_id,
            StepSample(kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=8,
                       kv_tokens=4096, n_steps=64, median_s=0.006, p10_s=0.006, p90_s=0.006),
        )
        # Read through a *separate* connection: only committed rows are visible.
        side = sqlite3.connect(str(path))
        try:
            (count,) = side.execute("SELECT COUNT(*) FROM step_samples").fetchone()
        finally:
            side.close()
        assert count == 1


def test_holdout_filter_separates_fit_from_evaluation(tmp_path):
    with ProfileDB.open(tmp_path / "p.sqlite") as db:
        run_id = _run(db)
        for i, holdout in enumerate([False, False, True]):
            db.add_step_sample(
                run_id,
                StepSample(kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=8 + i,
                           kv_tokens=4096, n_steps=64, median_s=0.006, p10_s=0.006,
                           p90_s=0.006, holdout=holdout),
            )
        assert len(db.step_samples(run_id, holdout=False)) == 2
        assert len(db.step_samples(run_id, holdout=True)) == 1


def test_completed_points_enables_resume(tmp_path):
    with ProfileDB.open(tmp_path / "p.sqlite") as db:
        run_id = _run(db)
        db.add_step_sample(
            run_id,
            StepSample(kind="decode", tp_size=1, kv_dtype="bf16", batched_tokens=16,
                       kv_tokens=8192, n_steps=64, median_s=0.007, p10_s=0.007, p90_s=0.007),
        )
        assert ("decode", 1, "bf16", 16, 8192) in db.completed_points(run_id)
        assert ("decode", 1, "bf16", 32, 8192) not in db.completed_points(run_id)


def test_schema_version_mismatch_refuses(tmp_path):
    path = tmp_path / "p.sqlite"
    with ProfileDB.open(path):
        pass
    conn = sqlite3.connect(str(path))
    conn.execute("UPDATE meta SET value = '99' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    with pytest.raises(SchemaVersionError, match="schema version 99"), ProfileDB.open(path):
        pass


def test_acceptance_round_trip_yields_wilson_profile(tmp_path):
    with ProfileDB.open(tmp_path / "p.sqlite") as db:
        run_id = _run(db)
        db.add_acceptance(
            run_id, proposer="eagle3", domain="gsm8k",
            attempts=(1000, 700, 500), accepts=(700, 500, 350),
        )
        profile = db.acceptance_profile(proposer="eagle3", domain="gsm8k")
        assert profile.ci_method is CIMethod.WILSON
        assert profile.alpha == pytest.approx((0.7, 0.7142857142857143, 0.7))
        assert profile.n_samples == (1000, 700, 500)


def test_acceptance_replaces_rather_than_accumulates(tmp_path):
    """A resumed probe rewrites the full histogram; adding would double-count."""
    with ProfileDB.open(tmp_path / "p.sqlite") as db:
        run_id = _run(db)
        db.add_acceptance(run_id, proposer="ngram", domain="cnn",
                          attempts=(100, 50), accepts=(50, 25))
        db.add_acceptance(run_id, proposer="ngram", domain="cnn",
                          attempts=(200, 100), accepts=(100, 50))
        profile = db.acceptance_profile(proposer="ngram", domain="cnn")
        assert profile.n_samples == (200, 100)


def test_missing_acceptance_raises_rather_than_defaulting(tmp_path):
    with ProfileDB.open(tmp_path / "p.sqlite") as db:
        _run(db)
        with pytest.raises(LookupError):
            db.acceptance_profile(proposer="eagle3", domain="nonexistent")
