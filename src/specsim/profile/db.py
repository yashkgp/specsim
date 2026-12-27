"""The ProfileDB: where self-measured numbers live.

specsim ships exactly one of these -- an L40S sweep, in ``specsim/validate/self_measured/``,
reachable from code via :func:`bundled_profile_dbs`. It is the whole of specsim's
:class:`specsim.types.Provenance.SELF_MEASURED` tier. Every coefficient in
:mod:`specsim.constants` still traces to a datasheet or someone else's published fit,
because the device that got measured is not the H100 those constants describe (D-014).

Two design commitments, both of which exist because the producer runs on a metered GPU:

**Every sample is durable the moment it is taken.** ``add_*`` commits immediately rather
than batching. A sweep that is killed at minute 40 -- by a spot reclaim, an OOM, or a
wall-clock budget guard -- keeps the 40 minutes it paid for. This is not a nicety: at
London p5.4xlarge rates a re-run of a lost sweep costs about $14.

**Metadata that invalidates a sample is stored with the sample, not alongside it.**
``clocks_locked`` and ``vllm_version`` both change what a number means -- the first widens
its interval (:data:`specsim.constants.UNLOCKED_CLOCK_CI_WIDENING`), the second makes
``PER_STEP_OVERHEAD_S`` non-transferable (VALIDATION.md, "where specsim is wrong" #10).
A DB that recorded the times but not these would produce numbers nobody can later audit.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from specsim.spec_decode.acceptance import AcceptanceProfile, CIMethod
from specsim.types import DeployConfig

SCHEMA_VERSION = 1
"""Must match ``[tool.specsim] profiledb_schema_version`` in pyproject.toml."""

SampleKind = Literal["decode", "prefill", "verify"]

SELF_MEASURED_DIR = Path(__file__).parents[1] / "validate" / "self_measured"
"""Where the ProfileDBs specsim measured itself live, inside the installed package.

Bundled rather than left in the repo root so that ``pip install specsim-vllm`` and a git
checkout agree about what has been measured. A user who cannot open the evidence cannot
audit the claim, and a provenance tier nobody can inspect is a badge, not a fact.
"""


def bundled_profile_dbs() -> list[Path]:
    """Every self-measured ProfileDB shipped with this specsim, sorted by filename."""
    if not SELF_MEASURED_DIR.is_dir():
        return []
    return sorted(SELF_MEASURED_DIR.glob("*.sqlite"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (
    key   TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

-- One row per profiling session. Everything that makes a measurement interpretable --
-- or non-transferable -- hangs off here.
CREATE TABLE IF NOT EXISTS runs (
    run_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    started_utc     TEXT    NOT NULL,
    device          TEXT    NOT NULL,  -- must match a specsim hw/devices/*.yaml name
    model_hf_id     TEXT    NOT NULL,
    vllm_version    TEXT    NOT NULL,
    specsim_version TEXT    NOT NULL,
    clocks_locked   INTEGER NOT NULL,  -- 0 widens every interval by 1.5x
    gpu_name        TEXT,              -- nvidia-smi name; guards against SXM/PCIe mixups
    driver_version  TEXT,
    notes           TEXT
);

-- A forward pass at a known (batched_tokens, kv_tokens) operating point. This is exactly
-- the pair specsim.cost.analytic.LinearStepModel consumes, so the fit is a straight
-- least-squares over these rows with no reshaping.
CREATE TABLE IF NOT EXISTS step_samples (
    run_id          INTEGER NOT NULL REFERENCES runs(run_id),
    kind            TEXT    NOT NULL,
    tp_size         INTEGER NOT NULL,
    kv_dtype        TEXT    NOT NULL,
    batched_tokens  INTEGER NOT NULL,
    kv_tokens       INTEGER NOT NULL,
    n_steps         INTEGER NOT NULL,
    median_s        REAL    NOT NULL,
    p10_s           REAL    NOT NULL,
    p90_s           REAL    NOT NULL,
    predicted_s     REAL,              -- specsim's prediction at collection time
    holdout         INTEGER NOT NULL DEFAULT 0
);

-- vLLM's own reported KV block count. Nets out the activation term, which is why it is
-- the validation target rather than the activation figure in isolation.
CREATE TABLE IF NOT EXISTS kv_block_samples (
    run_id                 INTEGER NOT NULL REFERENCES runs(run_id),
    tp_size                INTEGER NOT NULL,
    kv_dtype               TEXT    NOT NULL,
    max_num_seqs           INTEGER NOT NULL,
    max_num_batched_tokens INTEGER NOT NULL,
    gpu_memory_utilization REAL    NOT NULL,
    num_gpu_blocks         INTEGER NOT NULL,
    block_size             INTEGER NOT NULL,
    predicted_blocks       REAL
);

-- Per-position acceptance counts. attempts[i] is rounds that REACHED position i, so
-- accepts/attempts is directly the conditional alpha and Wilson intervals apply --
-- the shape AcceptanceProfile.from_counts wants.
CREATE TABLE IF NOT EXISTS acceptance_samples (
    run_id   INTEGER NOT NULL REFERENCES runs(run_id),
    proposer TEXT    NOT NULL,
    domain   TEXT    NOT NULL,
    position INTEGER NOT NULL,
    attempts INTEGER NOT NULL,
    accepts  INTEGER NOT NULL,
    PRIMARY KEY (run_id, proposer, domain, position)
);
"""


class SchemaVersionError(RuntimeError):
    """The DB on disk was written by an incompatible version of specsim."""


@dataclass(frozen=True)
class RunMeta:
    """Everything needed to decide whether a run's samples still mean anything."""

    run_id: int
    started_utc: str
    device: str
    model_hf_id: str
    vllm_version: str
    specsim_version: str
    clocks_locked: bool
    gpu_name: str | None = None
    driver_version: str | None = None
    notes: str | None = None


@dataclass(frozen=True)
class StepSample:
    kind: SampleKind
    tp_size: int
    kv_dtype: str
    batched_tokens: int
    kv_tokens: int
    n_steps: int
    median_s: float
    p10_s: float
    p90_s: float
    predicted_s: float | None = None
    holdout: bool = False


class ProfileDB:
    """SQLite store for self-measured operator and acceptance data.

    Open with :meth:`open`; it is a context manager::

        with ProfileDB.open("h100.sqlite") as db:
            run = db.start_run(device="h100_sxm", ...)
            db.add_step_sample(run, sample)
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    # -- lifecycle ---------------------------------------------------------------------

    @classmethod
    @contextmanager
    def open(cls, path: str | Path) -> Iterator[ProfileDB]:
        conn = sqlite3.connect(str(path))
        conn.row_factory = sqlite3.Row
        try:
            conn.executescript(_SCHEMA)
            cls._check_or_stamp_version(conn)
            yield cls(conn)
        finally:
            conn.close()

    @staticmethod
    def _check_or_stamp_version(conn: sqlite3.Connection) -> None:
        row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO meta (key, value) VALUES ('schema_version', ?)",
                (str(SCHEMA_VERSION),),
            )
            conn.commit()
            return
        found = int(row["value"])
        if found != SCHEMA_VERSION:
            raise SchemaVersionError(
                f"ProfileDB schema version {found} on disk, this specsim writes "
                f"{SCHEMA_VERSION}. Refusing to mix them -- a silently migrated operator "
                "table is a wrong prediction with a confident interval."
            )

    # -- writing -----------------------------------------------------------------------

    def start_run(
        self,
        *,
        started_utc: str,
        device: str,
        model_hf_id: str,
        vllm_version: str,
        specsim_version: str,
        clocks_locked: bool,
        gpu_name: str | None = None,
        driver_version: str | None = None,
        notes: str | None = None,
    ) -> int:
        cur = self._conn.execute(
            "INSERT INTO runs (started_utc, device, model_hf_id, vllm_version, "
            "specsim_version, clocks_locked, gpu_name, driver_version, notes) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                started_utc, device, model_hf_id, vllm_version, specsim_version,
                int(clocks_locked), gpu_name, driver_version, notes,
            ),
        )
        self._conn.commit()
        run_id = cur.lastrowid
        assert run_id is not None
        return run_id

    def add_step_sample(self, run_id: int, s: StepSample) -> None:
        """Commits immediately -- see the module docstring on durability."""
        self._conn.execute(
            "INSERT INTO step_samples (run_id, kind, tp_size, kv_dtype, batched_tokens, "
            "kv_tokens, n_steps, median_s, p10_s, p90_s, predicted_s, holdout) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, s.kind, s.tp_size, s.kv_dtype, s.batched_tokens, s.kv_tokens,
                s.n_steps, s.median_s, s.p10_s, s.p90_s, s.predicted_s, int(s.holdout),
            ),
        )
        self._conn.commit()

    def has_kv_blocks(self, run_id: int, cfg: DeployConfig) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM kv_block_samples WHERE run_id=? AND tp_size=? AND kv_dtype=? "
            "AND max_num_seqs=? AND max_num_batched_tokens=? AND gpu_memory_utilization=?",
            (run_id, cfg.tp_size, cfg.kv_dtype, cfg.max_num_seqs, cfg.max_num_batched_tokens,
             cfg.gpu_memory_utilization),
        ).fetchone()
        return row is not None

    def add_kv_blocks(
        self,
        run_id: int,
        *,
        tp_size: int,
        kv_dtype: str,
        max_num_seqs: int,
        max_num_batched_tokens: int,
        gpu_memory_utilization: float,
        num_gpu_blocks: int,
        block_size: int,
        predicted_blocks: float | None = None,
    ) -> None:
        self._conn.execute(
            "INSERT INTO kv_block_samples (run_id, tp_size, kv_dtype, max_num_seqs, "
            "max_num_batched_tokens, gpu_memory_utilization, num_gpu_blocks, block_size, "
            "predicted_blocks) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                run_id, tp_size, kv_dtype, max_num_seqs, max_num_batched_tokens,
                gpu_memory_utilization, num_gpu_blocks, block_size, predicted_blocks,
            ),
        )
        self._conn.commit()

    def add_acceptance(
        self,
        run_id: int,
        *,
        proposer: str,
        domain: str,
        attempts: Sequence[int],
        accepts: Sequence[int],
    ) -> None:
        """Store per-position counts, replacing any earlier counts for this triple.

        Replacement rather than accumulation is deliberate: the probe recomputes the full
        histogram from all rounds it has seen, so a resumed probe writes a superset. Adding
        would double-count the overlap.
        """
        if len(attempts) != len(accepts):
            raise ValueError("attempts and accepts must have the same length")
        self._conn.executemany(
            "INSERT OR REPLACE INTO acceptance_samples "
            "(run_id, proposer, domain, position, attempts, accepts) VALUES (?, ?, ?, ?, ?, ?)",
            [
                (run_id, proposer, domain, i, int(n), int(s))
                for i, (n, s) in enumerate(zip(attempts, accepts, strict=True))
            ],
        )
        self._conn.commit()

    # -- reading -----------------------------------------------------------------------

    def runs(self) -> list[RunMeta]:
        rows = self._conn.execute("SELECT * FROM runs ORDER BY run_id").fetchall()
        return [
            RunMeta(
                run_id=r["run_id"], started_utc=r["started_utc"], device=r["device"],
                model_hf_id=r["model_hf_id"], vllm_version=r["vllm_version"],
                specsim_version=r["specsim_version"],
                clocks_locked=bool(r["clocks_locked"]), gpu_name=r["gpu_name"],
                driver_version=r["driver_version"], notes=r["notes"],
            )
            for r in rows
        ]

    def step_samples(
        self,
        run_id: int | None = None,
        *,
        kind: SampleKind | None = None,
        holdout: bool | None = None,
    ) -> list[StepSample]:
        sql = "SELECT * FROM step_samples WHERE 1=1"
        params: list[object] = []
        if run_id is not None:
            sql += " AND run_id = ?"
            params.append(run_id)
        if kind is not None:
            sql += " AND kind = ?"
            params.append(kind)
        if holdout is not None:
            sql += " AND holdout = ?"
            params.append(int(holdout))
        rows = self._conn.execute(sql, params).fetchall()
        return [
            StepSample(
                kind=r["kind"], tp_size=r["tp_size"], kv_dtype=r["kv_dtype"],
                batched_tokens=r["batched_tokens"], kv_tokens=r["kv_tokens"],
                n_steps=r["n_steps"], median_s=r["median_s"], p10_s=r["p10_s"],
                p90_s=r["p90_s"], predicted_s=r["predicted_s"], holdout=bool(r["holdout"]),
            )
            for r in rows
        ]

    def completed_points(self, run_id: int) -> set[tuple[str, int, str, int, int]]:
        """``(kind, tp, kv_dtype, batched_tokens, kv_tokens)`` already measured.

        The collector consults this to skip work on resume, which is what makes a
        budget-killed sweep cheap to finish rather than expensive to repeat.
        """
        rows = self._conn.execute(
            "SELECT kind, tp_size, kv_dtype, batched_tokens, kv_tokens "
            "FROM step_samples WHERE run_id = ?",
            (run_id,),
        ).fetchall()
        return {
            (r["kind"], r["tp_size"], r["kv_dtype"], r["batched_tokens"], r["kv_tokens"])
            for r in rows
        }

    def acceptance_profile(
        self,
        *,
        proposer: str,
        domain: str,
        run_id: int | None = None,
        target_model: str | None = None,
    ) -> AcceptanceProfile:
        """Rebuild an :class:`AcceptanceProfile` from stored counts.

        Comes back with :attr:`CIMethod.WILSON`, not the DOMAIN_SPREAD default -- once you
        hold real per-position counts the interval should reflect *this* measurement's
        sample size rather than a literature-derived cross-domain spread.
        """
        sql = (
            "SELECT position, attempts, accepts FROM acceptance_samples "
            "WHERE proposer = ? AND domain = ?"
        )
        params: list[object] = [proposer, domain]
        if run_id is not None:
            sql += " AND run_id = ?"
            params.append(run_id)
        sql += " ORDER BY position"
        rows = self._conn.execute(sql, params).fetchall()
        if not rows:
            raise LookupError(f"no acceptance samples for proposer={proposer!r} domain={domain!r}")

        if target_model is None:
            meta = self.runs()
            if not meta:
                raise LookupError("no runs in this DB to source a target model from")
            target_model = meta[-1].model_hf_id

        profile = AcceptanceProfile.from_counts(
            attempts=tuple(int(r["attempts"]) for r in rows),
            accepts=tuple(int(r["accepts"]) for r in rows),
            proposer=proposer,
            target_model=target_model,
            domain=domain,
            sources=("self-measured",),
        )
        # from_counts already selects WILSON when counts are present; assert the
        # invariant rather than trusting it silently.
        if profile.ci_method is not CIMethod.WILSON:
            raise AssertionError(
                "counts were supplied but the profile did not select Wilson intervals"
            )
        return profile
