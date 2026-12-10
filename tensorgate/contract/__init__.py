"""TensorGate Compiler Interoperability Contract (v0.3).

Language-neutral, versioned tensor interchange contract for BabelCompiler
and MetaField. Pure numerical / structural boundary — no inference runtime
or compiler implementation.
"""

from __future__ import annotations

from .constants import (
    CONTRACT_SCHEMA_ID,
    CONTRACT_SCHEMA_VERSION,
    SUPPORTED_DTYPES,
    COMPLEX_DTYPES,
    LOSSY_DTYPE_CONVERSIONS,
)
from .descriptor_v03 import (
    TensorDescriptorV03,
    ComplexRepresentation,
    DeviceRef,
    SemanticIdentity,
    NumericalPrecision,
    build_descriptor_v03,
    descriptor_from_numpy,
)
from .serialization_v03 import (
    canonical_json,
    content_identity,
    serialize_descriptor,
    deserialize_descriptor,
    descriptor_content_hash,
)
from .compatibility_v03 import (
    ConversionReceipt,
    ConversionAuthorization,
    check_descriptor_compatibility,
    plan_conversion,
    apply_conversion,
    reject_lossy_unless_authorized,
)
from .validation import (
    validate_descriptor,
    validate_shape_strides,
    validate_complex_representation,
)

__all__ = [
    "CONTRACT_SCHEMA_ID",
    "CONTRACT_SCHEMA_VERSION",
    "SUPPORTED_DTYPES",
    "COMPLEX_DTYPES",
    "LOSSY_DTYPE_CONVERSIONS",
    "TensorDescriptorV03",
    "ComplexRepresentation",
    "DeviceRef",
    "SemanticIdentity",
    "NumericalPrecision",
    "build_descriptor_v03",
    "descriptor_from_numpy",
    "canonical_json",
    "content_identity",
    "serialize_descriptor",
    "deserialize_descriptor",
    "descriptor_content_hash",
    "ConversionReceipt",
    "ConversionAuthorization",
    "check_descriptor_compatibility",
    "plan_conversion",
    "apply_conversion",
    "reject_lossy_unless_authorized",
    "validate_descriptor",
    "validate_shape_strides",
    "validate_complex_representation",
]
