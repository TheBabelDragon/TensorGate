"""Validation helpers for TensorDescriptorV03."""

from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

from .constants import (
    CONTRACT_SCHEMA_ID,
    CONTRACT_SCHEMA_VERSION,
    SUPPORTED_DTYPES,
    COMPLEX_DTYPES,
    LAYOUT_C,
    LAYOUT_F,
    LAYOUT_STRIDED,
    LAYOUT_UNKNOWN,
    COMPLEX_STORAGE_NATIVE,
    COMPLEX_STORAGE_INTERLEAVED,
    COMPLEX_STORAGE_SEPARATE,
)
from .descriptor_v03 import TensorDescriptorV03, ComplexRepresentation
from ..errors import ValidationError


def validate_shape_strides(
    shape: Sequence[int],
    strides: Optional[Sequence[int]],
    layout: str,
) -> None:
    """Validate shape and strides consistency."""
    if any(int(s) < 0 for s in shape):
        raise ValidationError(f"negative dimension in shape: {tuple(shape)}")
    if strides is None:
        return
    if len(strides) != len(shape):
        raise ValidationError(
            f"strides length {len(strides)} != rank {len(shape)}"
        )
    if any(int(s) < 0 for s in strides):
        # Negative strides are unusual; reject for interop stability.
        raise ValidationError(f"negative stride not supported in interop contract: {tuple(strides)}")
    if layout in (LAYOUT_C, LAYOUT_F) and shape:
        # Soft check: warn-level inconsistencies are allowed for UNKNOWN/strided only.
        pass


def validate_complex_representation(
    dtype: str,
    complex_repr: Optional[ComplexRepresentation],
) -> None:
    """Require explicit complex_repr for complex dtypes."""
    if dtype not in COMPLEX_DTYPES:
        return
    if complex_repr is None:
        raise ValidationError(
            f"complex dtype {dtype} requires complex_repr in interop contract"
        )
    allowed = {
        COMPLEX_STORAGE_NATIVE,
        COMPLEX_STORAGE_INTERLEAVED,
        COMPLEX_STORAGE_SEPARATE,
    }
    if complex_repr.storage not in allowed:
        raise ValidationError(
            f"unsupported complex storage {complex_repr.storage!r}; "
            f"expected one of {sorted(allowed)}"
        )
    if complex_repr.storage == COMPLEX_STORAGE_NATIVE:
        if dtype == "complex64" and complex_repr.imag_byte_offset not in (None, 4):
            raise ValidationError("complex64 native imag_byte_offset must be 4")
        if dtype == "complex128" and complex_repr.imag_byte_offset not in (None, 8):
            raise ValidationError("complex128 native imag_byte_offset must be 8")


def validate_descriptor(desc: TensorDescriptorV03) -> None:
    """Fail-closed validation of a TensorDescriptorV03."""
    if desc.schema_id != CONTRACT_SCHEMA_ID:
        raise ValidationError(
            f"unexpected schema_id: {desc.schema_id!r} (expected {CONTRACT_SCHEMA_ID!r})"
        )
    # Allow minor/patch drift within major 0 for forward compatibility of fixtures.
    try:
        major = int(str(desc.schema_version).split(".")[0])
    except ValueError as e:
        raise ValidationError(f"unparseable schema_version: {desc.schema_version!r}") from e
    if major != 0:
        raise ValidationError(
            f"unsupported schema major version: {desc.schema_version} (supported major=0)"
        )

    if desc.dtype not in SUPPORTED_DTYPES:
        raise ValidationError(f"unsupported dtype: {desc.dtype!r}")

    validate_shape_strides(desc.shape, desc.strides, desc.layout)

    if desc.layout not in (LAYOUT_C, LAYOUT_F, LAYOUT_STRIDED, LAYOUT_UNKNOWN):
        raise ValidationError(f"unsupported layout: {desc.layout!r}")

    validate_complex_representation(desc.dtype, desc.complex_repr)

    if desc.content_hash and len(desc.content_hash) != 64:
        # SHA-256 hex
        raise ValidationError(
            f"content_hash must be 64-char hex SHA-256, got length {len(desc.content_hash)}"
        )
    if desc.content_hash and any(c not in "0123456789abcdef" for c in desc.content_hash.lower()):
        raise ValidationError("content_hash must be hexadecimal")
