"""Turn a recommendation into a command you can run.

This module is the point of specsim. Everything upstream exists so that this can emit a
``num_speculative_tokens_per_batch_size`` table -- a field vLLM already accepts and gives
no methodology for filling in -- inside a runnable ``vllm serve`` line, with a diff against
whatever flags the user is running today.

Emitted flags are checked against a snapshot of vLLM's CLI surface taken from the pinned
version's source (``schema/vllm_0_27_1.json``). That replaces the spec's "the command
starts successfully" acceptance criterion, which needs a GPU we do not have: a flag that
does not exist in the pinned ``arg_utils.py`` is caught here instead of at the user's
first deploy.
"""

from __future__ import annotations

import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from specsim.spec_decode.step_model import CurvePoint
from specsim.types import DeployConfig

_SCHEMA_DIR = Path(__file__).parent / "schema"
PINNED_VLLM = "0.27.1"


class UnknownFlagError(ValueError):
    """Raised when specsim would emit a flag the pinned vLLM does not accept."""


@functools.cache
def vllm_schema() -> dict[str, Any]:
    """The pinned vLLM CLI surface."""
    path = _SCHEMA_DIR / f"vllm_{PINNED_VLLM.replace('.', '_')}.json"
    with path.open() as fh:
        data: dict[str, Any] = json.load(fh)
    return data


def check_flag(flag: str) -> None:
    """Assert ``flag`` exists in the pinned vLLM. Raises :class:`UnknownFlagError`."""
    if flag not in vllm_schema()["serve_flags"]:
        raise UnknownFlagError(
            f"{flag!r} is not a vLLM {PINNED_VLLM} serve flag. specsim will not emit a "
            "command it cannot verify -- regenerate the schema snapshot if vLLM changed."
        )


# ---------------------------------------------------------------------------
# The dynamic speculative-decoding table
# ---------------------------------------------------------------------------


def dynamic_sd_table(
    curve: list[CurvePoint], *, max_batch_size: int
) -> list[tuple[int, int, int]]:
    """Collapse an optimal-``k`` curve into vLLM's ``[start_bs, end_bs, k]`` entries.

    vLLM's semantics, from ``vllm/config/speculative.py`` at the pinned version: each
    entry is ``(range_start, range_end, num_speculative_tokens)`` with an **inclusive**
    batch-size range, and ``k = 0`` disables speculation for that range.

    The curve is sampled at geometric batch sizes, so each sample's ``k`` is taken to hold
    from that batch size up to just below the next sample. Adjacent ranges with equal
    ``k`` are merged, which keeps the emitted table short enough to read and reason about
    -- a table with one entry per sampled batch size would be technically correct and
    practically useless.
    """
    if not curve:
        raise ValueError("cannot build a table from an empty curve")

    points = sorted(curve, key=lambda p: p.batch_size)
    spans: list[tuple[int, int, int]] = []
    for i, point in enumerate(points):
        start = point.batch_size
        if start > max_batch_size:
            break
        end = (
            min(points[i + 1].batch_size - 1, max_batch_size)
            if i + 1 < len(points)
            else max_batch_size
        )
        if end < start:
            continue
        spans.append((start, end, point.best_k))

    if not spans:
        raise ValueError(
            f"no curve point at or below max_batch_size={max_batch_size}; "
            "the curve must cover the configured concurrency"
        )

    merged: list[tuple[int, int, int]] = [spans[0]]
    for start, end, k in spans[1:]:
        prev_start, prev_end, prev_k = merged[-1]
        if k == prev_k and start == prev_end + 1:
            merged[-1] = (prev_start, end, k)
        else:
            merged.append((start, end, k))

    # vLLM matches a batch size against these ranges, so a gap means concurrency that
    # falls into no entry. Assert coverage rather than hoping.
    if merged[0][0] != 1:
        merged[0] = (1, merged[0][1], merged[0][2])
    if merged[-1][1] < max_batch_size:
        last_start, _, last_k = merged[-1]
        merged[-1] = (last_start, max_batch_size, last_k)
    return merged


def table_is_worth_emitting(table: list[tuple[int, int, int]]) -> bool:
    """Whether the table actually varies, or is just a constant dressed up as a schedule.

    If every range carries the same ``k``, a plain ``num_speculative_tokens`` says the same
    thing more simply, and emitting a schedule would imply we found load-dependence that
    we did not.
    """
    return len({k for _, _, k in table}) > 1


# ---------------------------------------------------------------------------
# Command generation
# ---------------------------------------------------------------------------

_PROPOSER_TO_VLLM_METHOD = {
    "ngram": "ngram",
    "eagle3": "eagle3",
    "mtp": "mtp",
    "draft": "draft_model",
}


def speculative_config(
    cfg: DeployConfig,
    table: list[tuple[int, int, int]] | None = None,
) -> dict[str, Any]:
    """The ``--speculative-config`` payload, validated against the pinned field names."""
    if cfg.proposer == "off":
        return {}

    method = _PROPOSER_TO_VLLM_METHOD.get(cfg.proposer)
    if method is None:
        raise ValueError(f"no vLLM speculative method for proposer {cfg.proposer!r}")

    payload: dict[str, Any] = {
        "method": method,
        "num_speculative_tokens": cfg.num_speculative_tokens,
    }
    if cfg.draft_model:
        payload["model"] = cfg.draft_model
    if table and table_is_worth_emitting(table):
        payload["num_speculative_tokens_per_batch_size"] = [list(t) for t in table]

    known = set(vllm_schema()["speculative_config_fields"])
    unknown = set(payload) - known
    if unknown:
        raise UnknownFlagError(
            f"speculative-config fields {sorted(unknown)} are not in vLLM {PINNED_VLLM}"
        )
    return payload


def serve_flags(
    model_id: str,
    cfg: DeployConfig,
    table: list[tuple[int, int, int]] | None = None,
) -> dict[str, str]:
    """Recommended flags as an ordered ``{flag: value}`` mapping."""
    flags: dict[str, str] = {
        "--tensor-parallel-size": str(cfg.tp_size),
        "--max-num-seqs": str(cfg.max_num_seqs),
        "--max-num-batched-tokens": str(cfg.max_num_batched_tokens),
        "--gpu-memory-utilization": f"{cfg.gpu_memory_utilization:g}",
    }
    if cfg.kv_dtype not in ("auto", cfg.dtype):
        flags["--kv-cache-dtype"] = cfg.kv_dtype
    if cfg.dtype != "bf16":
        flags["--dtype"] = cfg.dtype
    if cfg.proposer != "off":
        flags["--speculative-config"] = json.dumps(
            speculative_config(cfg, table), separators=(",", ":")
        )

    for flag in flags:
        check_flag(flag)
    return flags


def serve_command(
    model_id: str,
    cfg: DeployConfig,
    table: list[tuple[int, int, int]] | None = None,
    *,
    wrap: int = 78,
) -> str:
    """A runnable ``vllm serve`` line, wrapped for a terminal."""
    parts = [f"vllm serve {model_id}"]
    for flag, value in serve_flags(model_id, cfg, table).items():
        rendered = f"{flag} '{value}'" if flag == "--speculative-config" else f"{flag} {value}"
        parts.append(rendered)

    lines: list[str] = []
    current = parts[0]
    for part in parts[1:]:
        if len(current) + len(part) + 1 > wrap:
            lines.append(current + " \\")
            current = "  " + part
        else:
            current = f"{current} {part}"
    lines.append(current)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Flag diff
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FlagChange:
    flag: str
    before: str | None
    after: str | None

    def render(self) -> str:
        if self.before is None:
            return f"+{self.flag.lstrip('-')} {self.after}"
        if self.after is None:
            return f"-{self.flag.lstrip('-')} (was {self.before})"
        return f"{self.flag.lstrip('-')} {self.before} -> {self.after}"


def parse_current_flags(raw: str) -> dict[str, str]:
    """Parse a user's existing ``vllm serve`` arguments into ``{flag: value}``.

    Accepts what people actually paste: a full command line, bare flags, ``--flag=value``
    and ``--flag value``. Boolean flags map to ``"true"``.
    """
    tokens = raw.replace("\\\n", " ").split()
    out: dict[str, str] = {}
    i = 0
    while i < len(tokens):
        token = tokens[i]
        if not token.startswith("--"):
            i += 1
            continue
        if "=" in token:
            flag, value = token.split("=", 1)
            out[flag] = value.strip("'\"")
            i += 1
            continue
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            out[token] = tokens[i + 1].strip("'\"")
            i += 2
            continue
        out[token] = "true"
        i += 1
    return out


def flag_diff(current_raw: str, recommended: dict[str, str]) -> list[FlagChange]:
    """What to change, relative to what the user runs today.

    Only reports flags specsim has an opinion about. A user's unrelated flags -- served
    model name, API key, logging -- are left alone rather than reported as removals, since
    specsim has no basis for recommending their removal.
    """
    current = parse_current_flags(current_raw)
    changes: list[FlagChange] = []
    for flag, after in recommended.items():
        before = current.get(flag)
        if before is None:
            changes.append(FlagChange(flag, None, after))
        elif before != after:
            changes.append(FlagChange(flag, before, after))
    return changes


DATA_PARALLEL_WARNING = (
    "this table is ignored when --data-parallel-size > 1 "
    "(vLLM falls back to the static num_speculative_tokens)"
)
"""Emitted whenever a dynamic table is produced.

From vLLM's own documentation. It is a silent fallback, not an error, so a user running DP
would get none of the benefit and no indication why -- which makes it worth saying every
single time rather than burying in docs.
"""
