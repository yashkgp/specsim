"""Workload shapes: request ``(prompt_tokens, output_tokens)`` pairs.

Real request-length distributions matter more than they look. Context length is a
first-order input to the speculative-decoding prediction -- the KV-read term scales with
it, and whether a step is memory-bound or compute-bound follows from that. An early
version of specsim assumed 2048 tokens of context for a workload whose real average was
178 and over-predicted speedup by a third. See VALIDATION.md V-003.
"""

from __future__ import annotations

import json
from pathlib import Path

from specsim.validate.fetch import TRACE_DATASETS, fetch_acceptance_trace

SYNTHETIC_SHAPES: dict[str, tuple[int, int]] = {
    "short": (128, 128),
    "chat": (512, 256),
    "summarize": (4096, 256),
    "long-context": (32768, 512),
}
"""Named synthetic workloads, as ``(prompt, output)``."""


def synthetic(name: str, count: int = 300) -> list[tuple[int, int]]:
    if name not in SYNTHETIC_SHAPES:
        raise ValueError(
            f"unknown synthetic workload {name!r}; known: {sorted(SYNTHETIC_SHAPES)}"
        )
    return [SYNTHETIC_SHAPES[name]] * count


def from_jsonl(path: Path) -> list[tuple[int, int]]:
    """Read shapes from JSONL with ``prompt_token_ids`` / ``generated_token_ids``.

    This is the SpecDecode-Bench trace layout, which also covers custom traces exported
    in the same shape.
    """
    shapes: list[tuple[int, int]] = []
    with path.open() as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            record = json.loads(line)
            prompt = record.get("prompt_token_ids")
            output = record.get("generated_token_ids")
            if prompt is None or output is None:
                raise ValueError(
                    f"{path}: record {record.get('id')!r} lacks prompt_token_ids or "
                    "generated_token_ids"
                )
            shapes.append((len(prompt), len(output)))
    if not shapes:
        raise ValueError(f"{path}: no records")
    return shapes


def load_workload(name: str) -> list[tuple[int, int]]:
    """Resolve a workload name: a SpecDecode-Bench dataset, a synthetic, or a file path."""
    if name in TRACE_DATASETS:
        return from_jsonl(fetch_acceptance_trace(name))
    if name in SYNTHETIC_SHAPES:
        return synthetic(name)
    path = Path(name)
    if path.is_file():
        return from_jsonl(path)
    raise ValueError(
        f"unknown workload {name!r}. Options: {', '.join(TRACE_DATASETS)} (measured "
        f"traces), {', '.join(sorted(SYNTHETIC_SHAPES))} (synthetic), or a path to JSONL."
    )
