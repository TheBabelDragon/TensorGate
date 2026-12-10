"""
TensorGate — canonical numerical compatibility boundary for tensors
and neural-network weights across the BabelDragon compute stack.

TensorGate is where tensors go when they need to cross a boundary.

It is NOT a training framework, inference engine, field OS, transport
protocol, or operator implementation. It owns numerical representation
and compatibility only.
"""

from __future__ import annotations

__version__ = "0.3.0"
__software_id__ = f"tensorgate/{__version__}"

from .errors import (
    TensorGateError,
    CompatibilityError,
    ValidationError,
    SerializationError,
)
from .descriptor import TensorDescriptor
from .tensor import TensorSpec, BackendTensorSpec, as_numpy
from .inspect import analyze, describe
from .normalize import normalize
from .transform import transform, convert_dtype, clip
from .quantize import quantize, dequantize
from .compatibility import check_compatibility, adapt, compare, CompatibilityReport
from .serialization import save_tensor, load_tensor
from .provenance import ProvenanceRecord, TransformationRecord
from .lineage import (
    ComputationKind,
    TensorIdentity,
    ComputationalLineage,
    build_lineage,
    check_lineage_schema,
    attach_evidence_ref,
    identity_from_descriptor,
)
from .layout import Layout
from .latent import (
    LATENT_SCHEMA_ID,
    LATENT_SCHEMA_VERSION,
    LatentCompatibilityLevel,
    LatentCompatibilityReport,
    LatentStateDescription,
    LatentStateSpec,
    build_latent_lineage,
    check_latent_compatibility,
    compare_latent_states,
    describe_latent_state,
    deserialize_latent_state,
    latent_content_hash,
    latent_identity,
    serialize_latent_state,
)
from .model import (
    ModelManifest,
    TensorMeta,
    ShardInfo,
    inspect_model,
    load_model_directory,
)
from .model_transform import (
    TensorTransformSpec,
    TensorTransformResult,
    ModelTransformReport,
    transform_model,
    transform_model_report_path,
    SUPPORTED_OPS,
)

# Compiler Interoperability Contract v0.3
from .contract import (
    CONTRACT_SCHEMA_ID,
    CONTRACT_SCHEMA_VERSION,
    TensorDescriptorV03,
    ComplexRepresentation,
    DeviceRef,
    SemanticIdentity,
    NumericalPrecision,
    build_descriptor_v03,
    descriptor_from_numpy,
    serialize_descriptor,
    deserialize_descriptor,
    canonical_json,
    content_identity,
    check_descriptor_compatibility,
    ConversionAuthorization,
    ConversionReceipt,
    validate_descriptor,
)

__all__ = [
    "__version__",
    "__software_id__",
    "TensorGateError",
    "CompatibilityError",
    "ValidationError",
    "SerializationError",
    "TensorDescriptor",
    "TensorSpec",
    "BackendTensorSpec",
    "as_numpy",
    "analyze",
    "describe",
    "normalize",
    "transform",
    "convert_dtype",
    "clip",
    "quantize",
    "dequantize",
    "check_compatibility",
    "adapt",
    "compare",
    "CompatibilityReport",
    "save_tensor",
    "load_tensor",
    "ProvenanceRecord",
    "TransformationRecord",
    "ComputationKind",
    "TensorIdentity",
    "ComputationalLineage",
    "build_lineage",
    "check_lineage_schema",
    "attach_evidence_ref",
    "identity_from_descriptor",
    "Layout",
    "LATENT_SCHEMA_ID",
    "LATENT_SCHEMA_VERSION",
    "LatentCompatibilityLevel",
    "LatentCompatibilityReport",
    "LatentStateDescription",
    "LatentStateSpec",
    "build_latent_lineage",
    "check_latent_compatibility",
    "compare_latent_states",
    "describe_latent_state",
    "deserialize_latent_state",
    "latent_content_hash",
    "latent_identity",
    "serialize_latent_state",
    "ModelManifest",
    "TensorMeta",
    "ShardInfo",
    "inspect_model",
    "load_model_directory",
    "TensorTransformSpec",
    "TensorTransformResult",
    "ModelTransformReport",
    "transform_model",
    "transform_model_report_path",
    "SUPPORTED_OPS",
    "CONTRACT_SCHEMA_ID",
    "CONTRACT_SCHEMA_VERSION",
    "TensorDescriptorV03",
    "ComplexRepresentation",
    "DeviceRef",
    "SemanticIdentity",
    "NumericalPrecision",
    "build_descriptor_v03",
    "descriptor_from_numpy",
    "serialize_descriptor",
    "deserialize_descriptor",
    "canonical_json",
    "content_identity",
    "check_descriptor_compatibility",
    "ConversionAuthorization",
    "ConversionReceipt",
    "validate_descriptor",
]
