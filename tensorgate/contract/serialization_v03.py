"""Deterministic serialization and content identity for TensorDescriptorV03."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Optional, Sequence, Tuple

from .constants import CONTRACT_SCHEMA_ID, CONTRACT_SCHEMA_VERSION
from .descriptor_v03 import TensorDescriptorV03


def canonical_json(obj: Any) -> str:
    """Canonical JSON: sorted keys, no whitespace variance, UTF-8 safe.

    Ensures identical descriptors serialise to identical byte strings
    across languages (Python, Rust, etc.).
    """
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def descriptor_content_hash(desc: TensorDescriptorV03) -> str:
    """Hash of the structural descriptor fields (excluding content_hash itself).

    Used for descriptor-level identity independent of payload bytes.
    """
    d = desc.to_dict()
    d.pop("content_hash", None)
    payload = canonical_json(d).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def content_identity(
    arr,
    *,
    dtype: str,
    shape: Sequence[int],
    layout: str,
    scale: Optional[float] = None,
    zero_point: Optional[int] = None,
    quantization: Optional[str] = None,
) -> str:
    """Deterministic content identity from array bytes + structural metadata.

    Matches the spirit of the legacy ``_content_hash``: canonical little-endian
    contiguous bytes + dtype + shape + layout (+ quant metadata when present).
    """
    import numpy as np

    arr = np.asanyarray(arr)
    h = hashlib.sha256()
    h.update(str(tuple(int(s) for s in shape)).encode("utf-8"))
    h.update(str(dtype).encode("utf-8"))
    h.update(str(layout).encode("utf-8"))
    view = np.ascontiguousarray(arr)
    # Force little-endian view for cross-platform stability.
    if view.dtype.byteorder == ">":
        view = view.byteswap().view(view.dtype.newbyteorder("<"))
    elif view.dtype.byteorder == "=":
        # Native; if host is big-endian, swap.
        if not np.little_endian:
            view = view.byteswap().view(view.dtype.newbyteorder("<"))
    h.update(view.tobytes())
    for key, val in (("scale", scale), ("zero_point", zero_point), ("quantization", quantization)):
        if val is not None:
            h.update(f"{key}={val}".encode("utf-8"))
    return h.hexdigest()


def serialize_descriptor(desc: TensorDescriptorV03) -> str:
    """Serialize descriptor to canonical JSON string."""
    return canonical_json(desc.to_dict())


def deserialize_descriptor(text: str) -> TensorDescriptorV03:
    """Deserialize descriptor from JSON text."""
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("descriptor JSON must be an object")
    return TensorDescriptorV03.from_dict(data)


def serialize_descriptor_bytes(desc: TensorDescriptorV03) -> bytes:
    """UTF-8 bytes of canonical JSON (stable for hashing / fixtures)."""
    return serialize_descriptor(desc).encode("utf-8")
