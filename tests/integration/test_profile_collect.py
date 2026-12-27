"""The sweep driver: ordering, the budget guard, resume, and the end-to-end fit.

Every one of these runs against :class:`FakeBackend`, which is the point -- the whole
pipeline is exercised on a laptop, so the metered GPU only ever runs code that has
already worked.
"""

from __future__ import annotations

import pytest

from specsim.hw.device import load_device
from specsim.model.spec import load_model
from specsim.profile.acceptance_probe import (
    FakeAcceptanceSource,
    counts_from_accepted_lengths,
    domain_transfer_ratio,
    probe,
)
from specsim.profile.backend import FakeBackend
from specsim.profile.collect import (
    DEFAULT_ORDER,
    FIT,
    FIT_BATCHES,
    FIT_CONTEXTS,
    GEN_TOKENS,
    HOLDOUT,
    KV_BLOCKS,
    KV_CAPACITY_SAFETY,
    PREFILL,
    BudgetGuard,
    collect,
    kv_capacity_tokens,
)
from specsim.profile.db import ProfileDB
from specsim.profile.fit import evaluate_holdout, fit_linear_step_model

MODEL = "meta-llama/Llama-3.1-8B-Instruct"


@pytest.fixture
def env(tmp_path):
    device = load_device("h100_sxm")
    model = load_model(MODEL)
    return model, device, tmp_path / "profile.sqlite"


def _start(db: ProfileDB, backend: FakeBackend) -> int:
    return db.start_run(
        started_utc="2026-08-24T12:00:00Z", device="h100_sxm", model_hf_id=MODEL,
        vllm_version=backend.vllm_version, specsim_version="0.1.0.dev0",
        clocks_locked=True,
    )


def _generous() -> BudgetGuard:
    return BudgetGuard(budget_usd=1e6, hourly_usd=8.944, reserve_s=0.0)


def test_full_sweep_collects_every_stage(env):
    model, device, path = env
    backend = FakeBackend()
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        report = collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=_generous(), verbose=False,
        )
        assert report.stages_cut == []
        assert set(report.stages_completed) == {s.name for s in DEFAULT_ORDER}
        # 9 batches x 4 contexts for the fit and 4 x 3 for the holdout, at one KV dtype
        # -- an engine runs one dtype for its lifetime (D-017). Less the points whose KV
        # cannot fit: the grid deliberately extends past what one GPU holds, and those
        # are dropped rather than measured as a smaller batch (D-015). On an H100 at
        # bf16 that is 4 of 36 fit points and 1 of 12 holdout points.
        assert report.infeasible == {"fit": 4, "holdout": 1}
        assert report.taken["decode"] == (36 - 4) + (12 - 1)
        assert report.taken["prefill"] == 5 * 3
        assert report.taken["kv_blocks"] == 1
        assert not db.step_samples(run_id, kind="verify")


def test_stages_run_in_value_order(env):
    """A budget-cut sweep must lose the least valuable stage, not an arbitrary one."""
    assert DEFAULT_ORDER == (FIT, HOLDOUT, PREFILL, KV_BLOCKS)


def test_budget_exhaustion_stops_the_sweep_rather_than_skipping_ahead(env, monkeypatch):
    """Regression: a cut must not let a later, less valuable stage run anyway.

    Stages are value-ordered, so if stage N cannot be afforded, stage N+1 -- which is by
    construction worth less -- must not consume the remaining budget instead. An earlier
    version estimated per-stage costs differently and let ``rejection`` complete while
    ``kv_blocks`` was skipped, which is the exact inversion the ordering exists to stop.
    """
    model, device, path = env
    backend = FakeBackend()
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        budget = _generous()
        measure = backend.time_decode_step

        def exhaust_on_holdout(*, batch, prompt_len, gen_tokens):
            if batch == 3:  # first holdout batch
                budget.started -= budget.total_s
            return measure(batch=batch, prompt_len=prompt_len, gen_tokens=gen_tokens)

        monkeypatch.setattr(backend, "time_decode_step", exhaust_on_holdout)
        report = collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=budget, verbose=False,
        )
        assert report.stages_cut == ["holdout", "prefill", "kv_blocks"]
        assert "kv_blocks" not in report.taken
        # Whatever was cut, everything after it is also reported as unmeasured, and
        # nothing after the cut point ran.
        first_cut = next(
            i for i, s in enumerate(DEFAULT_ORDER) if s.name == report.stages_cut[0]
        )
        assert [s.name for s in DEFAULT_ORDER[first_cut:]] == report.stages_cut
        assert all(
            s.name not in report.stages_completed for s in DEFAULT_ORDER[first_cut:]
        )
        assert "fit" in report.stages_completed


def test_exhausted_budget_reports_what_was_not_measured(env):
    """Silent truncation reads as 'covered everything'. It must not be silent."""
    model, device, path = env
    backend = FakeBackend()
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        budget = BudgetGuard(budget_usd=0.001, hourly_usd=8.944, reserve_s=0.0)
        report = collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=budget, verbose=False,
        )
        assert report.stages_cut
        assert "NOT MEASURED" in report.summary()


def test_resume_skips_points_already_in_the_db(env):
    model, device, path = env
    with ProfileDB.open(path) as db:
        run_id = _start(db, FakeBackend())
        first = collect(
            FakeBackend(), db, run_id=run_id, model=model, device=device,
            budget=_generous(), verbose=False,
        )
        assert first.resumed == 0

        second_backend = FakeBackend()
        second = collect(
            second_backend, db, run_id=run_id, model=model, device=device,
            budget=_generous(), verbose=False,
        )
        assert second.resumed > 0
        assert second.taken.get("decode", 0) == 0
        # A resumed sweep must not re-measure: that is what makes a killed run cheap.
        assert second_backend.calls == []


def test_end_to_end_sweep_then_fit_recovers_the_backend(env):
    """The whole point, in one test: sweep -> DB -> fit -> holdout."""
    model, device, path = env
    backend = FakeBackend(c_fixed=6.0e-03, c_kv=4.0e-08, c_compute=2.2e-05, noise_rel=0.01)
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=_generous(), verbose=False, order=(FIT, HOLDOUT),
        )
        fit = fit_linear_step_model(
            db.step_samples(run_id, kind="decode", holdout=False), device_name="h100_sxm"
        )
        assert fit.model.c_fixed.mean == pytest.approx(6.0e-03, rel=0.05)
        assert fit.model.c_kv.mean == pytest.approx(4.0e-08, rel=0.05)
        assert fit.model.c_compute.mean == pytest.approx(2.2e-05, rel=0.05)

        holdout = evaluate_holdout(
            fit, db.step_samples(run_id, kind="decode", holdout=True)
        )
        assert holdout.meets(0.10), holdout.summary()


def test_predictions_are_stored_alongside_measurements(env):
    """So a systematically wrong number is visible during the run, not after."""
    model, device, path = env
    with ProfileDB.open(path) as db:
        run_id = _start(db, FakeBackend())
        collect(
            FakeBackend(), db, run_id=run_id, model=model, device=device,
            budget=_generous(), verbose=False, order=(FIT,),
        )
        samples = db.step_samples(run_id, kind="decode")
        assert samples
        assert all(s.predicted_s is not None and s.predicted_s > 0 for s in samples)


# -- acceptance probe --------------------------------------------------------------------


def test_counts_from_lengths_matches_the_telescoping_identity():
    lengths = [1] * 300 + [2] * 200 + [3] * 100
    attempts, accepts = counts_from_accepted_lengths(lengths)
    # N_ge = [_, 600, 300, 100]; alpha_1 = 300/600, alpha_2 = 100/300
    assert attempts == (600, 300)
    assert accepts == (300, 100)


def test_probe_recovers_the_alphas_it_was_given(env):
    _, _, path = env
    truth = (0.72, 0.70, 0.68, 0.66, 0.64)
    source = FakeAcceptanceSource(
        alphas={f"eagle3:{d}": truth for d in ("gsm8k", "cnn")}, k=5
    )
    with ProfileDB.open(path) as db:
        run_id = _start(db, FakeBackend())
        results = probe(
            source, db, run_id=run_id, target_model=MODEL,
            proposers=("eagle3",), domains=("gsm8k", "cnn"), n_requests=400, verbose=False,
        )
        assert len(results) == 2
        for result in results:
            for measured, expected in zip(result.profile.alpha, truth, strict=False):
                assert measured == pytest.approx(expected, abs=0.01)


def test_probe_result_survives_a_db_round_trip(env):
    _, _, path = env
    source = FakeAcceptanceSource()
    with ProfileDB.open(path) as db:
        run_id = _start(db, FakeBackend())
        probe(source, db, run_id=run_id, target_model=MODEL, proposers=("ngram",),
              domains=("cnn",), n_requests=100, verbose=False)
    with ProfileDB.open(path) as db:
        reread = db.acceptance_profile(proposer="ngram", domain="cnn")
        assert reread.alpha[0] == pytest.approx(0.70, abs=0.01)


def test_domain_transfer_ratio_detects_a_non_transferable_proposer(env):
    """The V-002 statistic: n-gram alpha_1 spans 4.1x across domains, EAGLE 1.03x."""
    _, _, path = env
    source = FakeAcceptanceSource(
        alphas={
            "ngram:gsm8k": (0.157, 0.6, 0.7, 0.8, 0.9),
            "ngram:instructcoder": (0.649, 0.9, 0.95, 0.96, 0.96),
            "eagle3:gsm8k": (0.716, 0.70, 0.69, 0.68, 0.67),
            "eagle3:instructcoder": (0.717, 0.70, 0.69, 0.68, 0.67),
        }
    )
    with ProfileDB.open(path) as db:
        run_id = _start(db, FakeBackend())
        results = probe(
            source, db, run_id=run_id, target_model=MODEL,
            proposers=("ngram", "eagle3"), domains=("gsm8k", "instructcoder"),
            n_requests=400, verbose=False,
        )
    assert domain_transfer_ratio(results, "ngram") == pytest.approx(4.13, abs=0.15)
    assert domain_transfer_ratio(results, "eagle3") == pytest.approx(1.00, abs=0.05)


def test_points_exceeding_kv_capacity_are_dropped_not_measured(env):
    """A point whose KV does not fit must be dropped, not silently mismeasured.

    vLLM's ``generate`` accepts any number of prompts and runs them in waves when they
    do not all fit, returning a time that divides out to a *smaller* batch than the one
    asked for -- recorded under the larger batch's label. No exception is raised, so the
    only defence is refusing to ask. Four of the 36 fit points exceed even an H100's KV
    capacity for Llama-3.1-8B, so this is not specific to a small fallback device.
    """
    model, device, path = env
    limit = KV_CAPACITY_SAFETY * kv_capacity_tokens(model, device, "bf16")
    over = [
        (b, c)
        for b in FIT_BATCHES
        for c in FIT_CONTEXTS
        if b * (c + GEN_TOKENS) > limit
    ]
    assert over, "grid no longer has an infeasible point; this test would prove nothing"

    backend = FakeBackend()
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        report = collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=_generous(), kv_dtypes=("bf16",), verbose=False,
        )
        # Dropped, and absent from the DB -- not merely flagged in the report.
        stored = {(r.batched_tokens, r.kv_tokens)
                  for r in db.step_samples(run_id, kind="decode", holdout=False)}

    assert report.infeasible["fit"] == len(over)
    for b, c in over:
        assert (b, b * (c + GEN_TOKENS // 2)) not in stored
    assert "exceeds device KV capacity" in report.summary()


def test_sweeping_a_dtype_the_engine_is_not_running_is_refused(env):
    """Recording a point under a KV dtype the engine never used must be impossible.

    An engine is built with one KV cache dtype and keeps it for its lifetime. An earlier
    version built one fp8 engine and then looped the grid over ("bf16", "fp8"), so half
    the rows claimed a cache format that was never used. fp8 halves the bytes per token,
    so c_kv differs by roughly 2x between them -- and the mislabelling was visible on the
    real run only because vLLM reported 386,736 KV tokens where the bf16 memory model
    predicted 183k.
    """
    model, device, path = env
    backend = FakeBackend(kv_cache_dtype="bf16")
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        with pytest.raises(ValueError, match="never used"):
            collect(
                backend, db, run_id=run_id, model=model, device=device,
                budget=_generous(), kv_dtypes=("bf16", "fp8"), verbose=False,
            )
        # The matching dtype is fine, and nothing from the refused call was recorded.
        report = collect(
            backend, db, run_id=run_id, model=model, device=device,
            budget=_generous(), kv_dtypes=("bf16",), verbose=False,
        )
        assert report.taken["decode"] > 0
        assert {r.kv_dtype for r in db.step_samples(run_id, kind="decode")} == {"bf16"}


def test_only_the_live_engine_config_is_measured_once(env):
    import sqlite3

    model, device, path = env
    backend = FakeBackend(max_num_seqs=96, max_num_batched_tokens=4096,
                          gpu_memory_utilization=0.87)
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        for _ in range(2):
            collect(backend, db, run_id=run_id, model=model, device=device,
                    budget=_generous(), order=(KV_BLOCKS,), verbose=False)
    with sqlite3.connect(path) as conn:
        rows = conn.execute(
            "SELECT max_num_seqs, max_num_batched_tokens, gpu_memory_utilization, "
            "num_gpu_blocks FROM kv_block_samples"
        ).fetchall()
    assert rows == [(96, 4096, 0.87, backend.num_gpu_blocks)]


def test_holdout_uses_the_running_cache_format(env):
    model, device, path = env
    backend = FakeBackend(kv_cache_dtype="fp8")
    with ProfileDB.open(path) as db:
        run_id = _start(db, backend)
        collect(backend, db, run_id=run_id, model=model, device=device,
                budget=_generous(), kv_dtypes=("fp8",), order=(HOLDOUT,), verbose=False)
        assert {s.kv_dtype for s in db.step_samples(run_id)} == {"fp8"}


def test_first_timed_difference_omits_the_warmup(monkeypatch):
    import sys
    from unittest.mock import Mock

    from specsim.profile.backend import VllmBackend

    monkeypatch.setitem(sys.modules, "vllm", Mock())
    backend = VllmBackend(MODEL)
    generate = Mock(side_effect=[20.0, 1.0, 1.63, 1.0, 1.63])
    monkeypatch.setattr(backend, "_generate_seconds", generate)
    for _ in range(2):
        t = backend.time_decode_step(batch=1, prompt_len=128, gen_tokens=64)
        assert t.median_s == pytest.approx(0.01)
    assert [call.kwargs["max_tokens"] for call in generate.call_args_list] == [2, 1, 64, 1, 64]


def test_acceptance_engine_startup_failure_preserves_the_fit(env, monkeypatch):
    import json
    from unittest.mock import Mock

    from specsim.profile import __main__ as profiler
    from specsim.profile import acceptance_probe, backend

    _, _, path = env
    out = path.with_suffix(".json")
    engine = FakeBackend()
    closed = Mock()
    monkeypatch.setattr(engine, "close", closed)
    monkeypatch.setattr(backend, "VllmBackend", lambda *args, **kwargs: engine)
    monkeypatch.setattr(profiler, "_nvidia_smi", lambda query: "mock")
    monkeypatch.setattr(acceptance_probe, "VllmAcceptanceSource",
                        Mock(side_effect=RuntimeError("second engine failed")))
    profiler.main(["--db", str(path), "--json-out", str(out), "--budget-usd", "1",
                   "--hourly-usd", "1"])
    closed.assert_called_once()
    result = json.loads(out.read_text())
    assert "fit" in result
    assert "second engine failed" in result["acceptance_error"]
