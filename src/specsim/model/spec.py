"""HuggingFace ``config.json`` -> :class:`~specsim.types.ModelSpec`.

Configs are vendored under ``configs/`` so tests run offline with no HF token; see
``configs/PROVENANCE.md``. A user-supplied path or an on-disk HF snapshot also works.

Parameter counts are computed from the architecture rather than read from a field,
because ``config.json`` does not carry one and the number matters: it drives the weight
term of the memory model, which gates the search prune.
"""

from __future__ import annotations

import functools
import json
from pathlib import Path
from typing import Any, Protocol

from specsim.hw.device import dtype_bytes
from specsim.model.families import deepseek_v3, llama, mixtral, qwen3
from specsim.types import ModelSpec

_CONFIG_DIR = Path(__file__).parent / "configs"


class FamilyParser(Protocol):
    """What a ``model/families/*.py`` module must expose.

    Declared as a Protocol rather than left implicit so that adding a family is a typed
    contract: a module that gets the signature wrong fails type-checking instead of
    failing at load time on an unfamiliar model.
    """

    def parse(
        self, raw: dict[str, Any], *, hf_id: str, dtype_bytes: int
    ) -> ModelSpec: ...

_FAMILY_PARSERS: dict[str, FamilyParser] = {
    "llama": llama,
    "mistral": llama,        # same block structure as llama for our purposes
    "qwen2": qwen3,
    "qwen3": qwen3,
    "mixtral": mixtral,
    "deepseek_v3": deepseek_v3,
    "deepseek_v2": deepseek_v3,  # same MLA structure
}


class UnknownModelError(LookupError):
    """Raised when a model id has no vendored config and no local path."""


class UnsupportedArchitectureError(NotImplementedError):
    """Raised for a ``model_type`` specsim has no parser for.

    Deliberately not a fallback to the llama parser. Guessing at an unknown
    architecture's KV layout is how DeepSeek-style models end up with KV-cache
    estimates off by more than an order of magnitude.
    """


def bundled_models() -> tuple[str, ...]:
    """Model ids with a vendored config, usable with no network."""
    return tuple(sorted(p.stem.replace("__", "/") for p in _CONFIG_DIR.glob("*.json")))


def _load_raw(hf_id_or_path: str) -> tuple[dict[str, Any], str]:
    """Return ``(config_dict, canonical_id)``."""
    path = Path(hf_id_or_path)
    if path.is_file():
        with path.open() as fh:
            return json.load(fh), path.stem
    if path.is_dir() and (path / "config.json").is_file():
        with (path / "config.json").open() as fh:
            return json.load(fh), path.name

    vendored = _CONFIG_DIR / f"{hf_id_or_path.replace('/', '__')}.json"
    if vendored.is_file():
        with vendored.open() as fh:
            return json.load(fh), hf_id_or_path

    raise UnknownModelError(
        f"no config for {hf_id_or_path!r}. Bundled: {', '.join(bundled_models())}. "
        "Pass a path to a local HF snapshot for anything else."
    )


@functools.cache
def load_model(hf_id_or_path: str, dtype: str = "bf16") -> ModelSpec:
    """Parse a model's architecture into a :class:`ModelSpec` at the given weight dtype."""
    raw, canonical = _load_raw(hf_id_or_path)

    model_type = raw.get("model_type")
    if model_type is None:
        raise UnsupportedArchitectureError(f"{canonical}: config.json has no model_type")

    parser = _FAMILY_PARSERS.get(model_type)
    if parser is None:
        raise UnsupportedArchitectureError(
            f"{canonical}: no parser for model_type={model_type!r}. "
            f"Supported: {', '.join(sorted(_FAMILY_PARSERS))}. specsim will not guess at "
            "an unknown attention or MoE layout -- KV-cache size would be unreliable."
        )

    return parser.parse(raw, hf_id=canonical, dtype_bytes=dtype_bytes(dtype))
