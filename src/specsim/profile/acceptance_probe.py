"""The acceptance sweep. The second of the two modules D-007 deferred.

Measures per-position conditional acceptance ``alpha_j`` for a proposer on a workload,
which is the one input specsim refuses to guess (``report/advise.py`` raises rather than
invent one).

**Why a histogram of accepted lengths is enough.** vLLM reports, per verification round,
how many tokens were accepted. That histogram determines every conditional alpha exactly,
with no model fitting, by the same telescoping identity ``validate/traces.py`` uses on
SpecDecode-Bench's published traces::

    N_ge[j]  = rounds that emitted at least j tokens
    alpha_j  = N_ge[j+1] / N_ge[j]

so ``attempts[j] = N_ge[j]`` and ``accepts[j] = N_ge[j+1]`` are directly the Wilson
numerator and denominator. Sharing the derivation with the validation path is deliberate:
a self-measured profile and a published one are then the same kind of object, and the
V-001 and V-002 findings can be re-tested on our own hardware rather than merely quoted.

The probe is cheap -- about nine minutes for two proposers across four workloads -- which
makes it the best value in the sweep after the coefficient fit itself.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from specsim.profile.db import ProfileDB
from specsim.spec_decode.acceptance import AcceptanceProfile

DEFAULT_DOMAINS: tuple[str, ...] = ("gsm8k", "sharegpt", "cnn", "instructcoder")
DEFAULT_PROPOSERS: tuple[str, ...] = ("eagle3", "ngram")


def counts_from_accepted_lengths(
    lengths: Sequence[int],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Per-position ``(attempts, accepts)`` from a list of per-round accepted lengths.

    ``attempts[i]`` counts rounds that reached draft position ``i+1`` at all, so
    ``accepts[i] / attempts[i]`` is the conditional acceptance and not a marginal one --
    the distinction V-001 turns on.
    """
    if not lengths:
        raise ValueError("no verification rounds")
    counts = Counter(int(x) for x in lengths)
    max_len = max(counts)
    if max_len < 2:
        raise ValueError(
            "every round accepted at most the bonus token; there is no draft position "
            "to estimate an acceptance rate for"
        )

    n_ge = [0] * (max_len + 2)
    running = 0
    for m in range(max_len, 0, -1):
        running += counts.get(m, 0)
        n_ge[m] = running

    attempts = tuple(n_ge[j] for j in range(1, max_len))
    accepts = tuple(n_ge[j + 1] for j in range(1, max_len))
    return attempts, accepts


HF_DOMAIN_DATASETS: dict[str, tuple[str, str | None, str, str]] = {
    # domain -> (hf dataset, config, split, text field)
    "gsm8k": ("openai/gsm8k", "main", "test", "question"),
    "cnn": ("abisee/cnn_dailymail", "3.0.0", "test", "article"),
    "sharegpt": ("anon8231489123/ShareGPT_Vicuna_unfiltered", None, "train", "conversations"),
    "instructcoder": ("likaixin/InstructCoder", None, "test", "input"),
}
"""Where each probe domain's prompts come from.

Real text, not synthetic token counts. This is not fussiness: n-gram proposal works by
finding a repeated suffix in the context, so its acceptance is a property of how
repetitive the *text* is (V-002 measured alpha_1 spanning 4.1x across these four
domains). Probing n-gram with length-matched filler would yield a number that looks
like a measurement and means nothing.
"""


def load_domain_prompts(domain: str, n_requests: int) -> list[str]:
    """Fetch real prompts for a probe domain.

    Requires ``datasets``, which is deliberately not a specsim dependency -- it is only
    needed on the machine running the probe, which by definition already has vLLM and a
    GPU.
    """
    spec = HF_DOMAIN_DATASETS.get(domain)
    if spec is None:
        raise ValueError(
            f"unknown probe domain {domain!r}; known: {sorted(HF_DOMAIN_DATASETS)}. "
            "Add it to HF_DOMAIN_DATASETS with a real text source rather than "
            "substituting synthetic prompts."
        )
    name, config, split, field_name = spec
    from datasets import load_dataset

    ds = load_dataset(name, config, split=split, streaming=True)
    prompts: list[str] = []
    for row in ds:
        value = row[field_name]
        if isinstance(value, list):  # sharegpt-style conversation records
            value = next((t.get("value", "") for t in value if isinstance(t, dict)), "")
        text = str(value).strip()
        if text:
            prompts.append(text)
        if len(prompts) >= n_requests:
            break
    if len(prompts) < n_requests:
        raise RuntimeError(
            f"{domain}: only {len(prompts)} prompts available, wanted {n_requests}"
        )
    return prompts


class AcceptanceSource(Protocol):
    """Yields per-round accepted lengths for a (proposer, domain) pair."""

    def accepted_lengths(self, *, proposer: str, domain: str, n_requests: int) -> list[int]: ...


@dataclass
class FakeAcceptanceSource:
    """Generates rounds from known conditional alphas, deterministically.

    A test can then assert that the probe *recovers* the alphas it was given, which is a
    real test of the telescoping conversion. Deterministic rather than sampled so a
    failure reproduces exactly.
    """

    alphas: dict[str, tuple[float, ...]] = field(default_factory=dict)
    k: int = 5
    default_alpha: tuple[float, ...] = (0.70, 0.68, 0.66, 0.64, 0.62)

    def accepted_lengths(self, *, proposer: str, domain: str, n_requests: int) -> list[int]:
        alpha = self.alphas.get(f"{proposer}:{domain}", self.default_alpha)
        rounds = max(n_requests, 1) * 64

        # Deterministic allocation: place exactly round(N * P(len == m)) rounds at each
        # length, where P follows from the cumulative products. No sampling noise, so the
        # recovered alphas equal the inputs to within integer rounding.
        cum = [1.0]
        for a in alpha[: self.k]:
            cum.append(cum[-1] * a)

        lengths: list[int] = []
        for m in range(1, self.k + 2):
            # P(exactly m tokens) = P(reach m) - P(reach m+1); index m-1 is "all of the
            # first m-1 draft positions accepted".
            p_reach = cum[m - 1]
            p_next = cum[m] if m < len(cum) else 0.0
            n = round(rounds * (p_reach - p_next))
            lengths.extend([m] * n)
        return lengths


class VllmAcceptanceSource:
    """Reads per-round accepted lengths from a real vLLM's spec-decoding metrics.

    .. warning::
       Requires CUDA and a proposer checkpoint; not exercised by the test suite. Like
       :class:`~specsim.profile.backend.VllmBackend`, the surface is kept minimal --
       generate, then read the acceptance counts vLLM already tracks.
    """

    def __init__(self, model: str, *, proposer_config: dict[str, object], **llm_kwargs: object):
        from vllm import LLM

        self._llm = LLM(model=model, speculative_config=proposer_config, **llm_kwargs)

    def accepted_lengths(self, *, proposer: str, domain: str, n_requests: int) -> list[int]:
        from vllm import SamplingParams

        prompts = load_domain_prompts(domain, n_requests)
        self._llm.generate(prompts, SamplingParams(max_tokens=256, temperature=0.0))

        metrics = getattr(self._llm.llm_engine, "get_metrics", None)
        if metrics is None:
            raise RuntimeError(
                "this vLLM build exposes no get_metrics(); per-position acceptance cannot "
                "be read. Do not fall back to a marginal estimate -- it would silently "
                "produce the constant-alpha error V-001 documents."
            )
        per_pos = _extract_acceptance_counts(metrics())
        return _lengths_from_position_counts(per_pos)

    def close(self) -> None:
        del self._llm


def _extract_acceptance_counts(metrics: object) -> list[int]:
    """Pull ``num_accepted_tokens_per_pos`` out of vLLM's metrics object."""
    for attr in ("num_accepted_tokens_per_pos", "accepted_tokens_per_pos"):
        value = getattr(metrics, attr, None)
        if isinstance(value, (list, tuple)) and value:
            return [int(x) for x in value]
    if isinstance(metrics, dict):
        for key in ("num_accepted_tokens_per_pos", "accepted_tokens_per_pos"):
            value = metrics.get(key)
            if isinstance(value, (list, tuple)) and value:
                return [int(x) for x in value]
    raise RuntimeError("no per-position acceptance counts in this vLLM's metrics")


def _lengths_from_position_counts(per_pos: Sequence[int]) -> list[int]:
    """Invert per-position accept counts back into a per-round length list.

    vLLM reports how many rounds accepted at position ``j``; that is exactly ``N_ge[j+1]``,
    so the difference between neighbours gives the number of rounds ending at each length.
    """
    lengths: list[int] = []
    for j, n_reached in enumerate(per_pos):
        n_next = per_pos[j + 1] if j + 1 < len(per_pos) else 0
        lengths.extend([j + 1] * max(0, n_reached - n_next))
    return lengths


@dataclass(frozen=True)
class ProbeResult:
    proposer: str
    domain: str
    rounds: int
    profile: AcceptanceProfile

    def line(self) -> str:
        alpha = " ".join(f"{a:.3f}" for a in self.profile.alpha[:5])
        mean_len = 1.0 + sum(self.profile.cumulative(len(self.profile.alpha)))
        return (
            f"  {self.proposer:8} {self.domain:14} rounds={self.rounds:>7}  "
            f"alpha=[{alpha}]  E[tokens]={mean_len:.3f}"
        )


def probe(
    source: AcceptanceSource,
    db: ProfileDB,
    *,
    run_id: int,
    target_model: str,
    proposers: Sequence[str] = DEFAULT_PROPOSERS,
    domains: Sequence[str] = DEFAULT_DOMAINS,
    n_requests: int = 400,
    verbose: bool = True,
) -> list[ProbeResult]:
    """Measure acceptance for every (proposer, domain) pair and store the counts."""
    results: list[ProbeResult] = []
    for proposer in proposers:
        for domain in domains:
            lengths = source.accepted_lengths(
                proposer=proposer, domain=domain, n_requests=n_requests
            )
            attempts, accepts = counts_from_accepted_lengths(lengths)
            db.add_acceptance(
                run_id, proposer=proposer, domain=domain, attempts=attempts, accepts=accepts
            )
            profile = AcceptanceProfile.from_counts(
                attempts=attempts, accepts=accepts, proposer=proposer,
                target_model=target_model, domain=domain, sources=("self-measured",),
            )
            result = ProbeResult(
                proposer=proposer, domain=domain, rounds=len(lengths), profile=profile
            )
            results.append(result)
            if verbose:
                print(result.line(), flush=True)
    return results


def domain_transfer_ratio(results: Sequence[ProbeResult], proposer: str) -> float:
    """Max/min of ``alpha_1`` across domains for one proposer -- the V-002 statistic.

    EAGLE measured 1.03x across four workloads and n-gram 4.1x, which is why specsim
    refuses to transfer an n-gram profile between domains. Re-measuring this is the
    cheapest way to check whether that finding holds on our own hardware.
    """
    firsts = [r.profile.alpha[0] for r in results if r.proposer == proposer and r.profile.alpha]
    if not firsts:
        raise LookupError(f"no results for proposer {proposer!r}")
    lo = min(firsts)
    if lo <= 0:
        raise ValueError(f"proposer {proposer!r} has a zero alpha_1; ratio undefined")
    return max(firsts) / lo
