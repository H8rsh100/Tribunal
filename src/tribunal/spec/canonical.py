"""Canonical JSON serialization and SHA-256 content hashing."""

from __future__ import annotations

import hashlib
import json
import math
from enum import Enum

from pydantic import BaseModel

type JsonScalar = bool | int | float | str | None
type JsonValue = JsonScalar | list["JsonValue"] | dict[str, "JsonValue"]


def normalize_for_canonical_json(value: object) -> JsonValue:
    """Convert a Python or Pydantic value into a finite, deterministic JSON structure."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, Enum):
        return normalize_for_canonical_json(value.value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            msg = f"Non-finite float {value!r} cannot be canonically serialized."
            raise ValueError(msg)
        return 0.0 if value == 0.0 else value
    if isinstance(value, str):
        return value
    if isinstance(value, BaseModel):
        return normalize_for_canonical_json(value.model_dump(mode="json"))
    if isinstance(value, list | tuple):
        return [normalize_for_canonical_json(item) for item in value]
    if isinstance(value, dict):
        normalized: dict[str, JsonValue] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                msg = f"Canonical JSON object keys must be strings, got {type(key).__name__}."
                raise TypeError(msg)
            normalized[key] = normalize_for_canonical_json(item)
        return normalized
    msg = f"Unsupported type for canonical JSON serialization: {type(value).__name__}."
    raise TypeError(msg)


def canonical_json_str(value: object) -> str:
    """Serialize ``value`` to sorted-key, zero-whitespace UTF-8 JSON text."""
    normalized = normalize_for_canonical_json(value)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json_bytes(value: object) -> bytes:
    """Serialize ``value`` to canonical UTF-8 JSON bytes."""
    return canonical_json_str(value).encode("utf-8")


def sha256_canonical(value: object) -> str:
    """Return the lowercase hexadecimal SHA-256 digest of ``canonical_json_bytes(value)``."""
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()
