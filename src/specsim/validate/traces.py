"""Turn SpecDecode-Bench accepted-length traces into :class:`AcceptanceProfile` objects.

Their trace format records, for each request, the accepted length of every verification
round::

    {"id": ..., "prompt_token_ids": [...], "generated_token_ids": [...],
     "acc_eagle": {"acc_len": [1, 5, 4, 3, 2, ...]},
     "acc_ngram": {"acc_len": [1, 1, 1, 1, ...]}}

``acc_len`` counts tokens *emitted* in that round, so it includes the always-accepted
bonus token: ``acc_len = 1 + accepted_drafts``.

Recovering per-position conditional acceptance
----------------------------------------------
Draft position ``j`` (1-indexed) is *attempted* in a round iff at least ``j-1`` drafts
were accepted, i.e. ``acc_len >= j``. It is *accepted* iff ``acc_len >= j+1``. So with
``N_ge[m] = #{rounds : acc_len >= m}``::

    alpha_j = N_ge[j+1] / N_ge[j]

which makes the cumulative product telescope::

    prod_{j=1..i} alpha_j = N_ge[i+1] / N_ge[1] = N_ge[i+1] / N

and therefore ``1 + sum_{i=1..k} prod alpha_j = 1 + sum_{m=2..k+1} N_ge[m]/N``, which is
exactly the empirical mean of ``acc_len`` once ``k`` reaches the longest observed run.
That identity is what ``tests/validation/test_acceptance_vs_measured.py`` checks: it means
the per-position model is not merely close to the measured accepted length, it is
algebraically the same quantity. Any discrepancy is an implementation bug, not modelling
error, which makes it a sharp test rather than a soft one.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from specsim.spec_decode.acceptance import AcceptanceProfile

PROPOSER_KEYS = {"eagle": "acc_eagle", "ngram": "acc_ngram"}

LLAMA_8B = "meta-llama/Llama-3.1-8B-Instruct"


@dataclass(frozen=True)
class TraceStats:
    """Per-position counts and summary for one (dataset, proposer) trace."""

    dataset: str
    proposer: str
    num_requests: int
    num_rounds: int
    max_accepted_length: int
    mean_accepted_length: float
    """Empirical mean of ``acc_len`` -- the measured quantity specsim must reproduce."""
    attempts: tuple[int, ...]
    accepts: tuple[int, ...]

    def to_profile(self, *, target_model: str = LLAMA_8B) -> AcceptanceProfile:
        """Build an :class:`AcceptanceProfile` with Wilson intervals from real counts."""
        return AcceptanceProfile.from_counts(
            attempts=self.attempts,
            accepts=self.accepts,
            proposer=self.proposer,
            target_model=target_model,
            domain=self.dataset,
            sources=("specdecode-bench",),
        )


def load_trace_stats(path: Path, proposer: str) -> TraceStats:
    """Parse one trace file into per-position counts for ``proposer``."""
    key = PROPOSER_KEYS.get(proposer)
    if key is None:
        raise ValueError(f"unknown proposer {proposer!r}; known: {sorted(PROPOSER_KEYS)}")

    lengths: list[int] = []
    num_requests = 0
    with path.open() as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            if key not in record:
                raise ValueError(f"{path}: record {record.get('id')!r} has no {key!r}")
            lengths.extend(int(x) for x in record[key]["acc_len"])
            num_requests += 1

    if not lengths:
        raise ValueError(f"{path}: no verification rounds found for {proposer!r}")

    counts = Counter(lengths)
    total = len(lengths)
    max_len = max(lengths)

    # N_ge[m] = rounds that emitted at least m tokens, built by a reverse running sum.
    n_ge = [0] * (max_len + 2)
    running = 0
    for m in range(max_len, 0, -1):
        running += counts.get(m, 0)
        n_ge[m] = running

    attempts = tuple(n_ge[j] for j in range(1, max_len))
    accepts = tuple(n_ge[j + 1] for j in range(1, max_len))

    return TraceStats(
        dataset=path.stem.replace("specdecode_bench_", ""),
        proposer=proposer,
        num_requests=num_requests,
        num_rounds=total,
        max_accepted_length=max_len,
        mean_accepted_length=sum(lengths) / total,
        attempts=attempts,
        accepts=accepts,
    )
