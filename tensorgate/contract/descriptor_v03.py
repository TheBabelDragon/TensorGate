"""Canonical versioned TensorDescriptor for compiler interoperability (v0.3).

Language-neutral structural + numerical description. No runtime tensor data
is required for identity or compatibility checks — only the descriptor.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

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
    DEVICE_CPU,
    DEVICE_UNKNOWN,
)


@dataclass(frozen=True)
class ComplexRepresentation:
    """Explicit complex tensor storage convention.

    Required for complex64 / complex128 when the consumer must reconstruct
    layout without assuming platform native complex ABI. Designed for
    SU(3) gauge-field workloads that need deterministic real/imag pairing.
    """

    storage: str = COMPLEX_STORAGE_NATIVE
    real_component: str = "real"
    imag_component: str = "imag"
    imag_byte_offset: Optional[int] = None

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {
            "storage": self.storage,
            "real_component": self.real_component,
            "imag_component": self.imag_component,
        }
        if self.imag_byte_offset is not None:
            d["imag_byte_offset"] = self.imag_byte_offset
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> Optional["ComplexRepresentation"]:
        if not d:
            return None
        return cls(
            storage=str(d.get("storage") or COMPLEX_STORAGE_NATIVE),
            real_component=str(d.get("real_component") or "real"),
            imag_component=str(d.get("imag_component") or "imag"),
            imag_byte_offset=d.get("imag_byte_offset"),
        )

    @classmethod
    def for_dtype(cls, dtype: str) -> "ComplexRepresentation":
        if dtype == "complex64":
            return cls(storage=COMPLEX_STORAGE_NATIVE, imag_byte_offset=4)
        if dtype == "complex128":
            return cls(storage=COMPLEX_STORAGE_NATIVE, imag_byte_offset=8)
        return cls()


@dataclass(frozen=True)
class DeviceRef:
    """Device placement hint (not a runtime handle)."""

    kind: str = DEVICE_CPU
    index: Optional[int] = None
    label: str = ""

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {"kind": self.kind}
        if self.index is not None:
            d["index"] = self.index
        if self.label:
            d["label"] = self.label
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "DeviceRef":
        if not d:
            return cls()
        return cls(
            kind=str(d.get("kind") or DEVICE_CPU),
            index=d.get("index"),
            label=str(d.get("label") or ""),
        )


@dataclass(frozen=True)
class SemanticIdentity:
    """Stable semantic identity beyond raw content hash."""

    role: str = ""
    domain: str = ""
    tensor_name: str = ""
    model_id: str = ""
    layer_id: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {}
        if self.role:
            d["role"] = self.role
        if self.domain:
            d["domain"] = self.domain
        if self.tensor_name:
            d["tensor_name"] = self.tensor_name
        if self.model_id:
            d["model_id"] = self.model_id
        if self.layer_id:
            d["layer_id"] = self.layer_id
        if self.extras:
            d["extras"] = dict(self.extras)
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "SemanticIdentity":
        if not d:
            return cls()
        return cls(
            role=str(d.get("role") or ""),
            domain=str(d.get("domain") or ""),
            tensor_name=str(d.get("tensor_name") or ""),
            model_id=str(d.get("model_id") or ""),
            layer_id=str(d.get("layer_id") or ""),
            extras=dict(d.get("extras") or {}),
        )


@dataclass(frozen=True)
class NumericalPrecision:
    """Declared numerical precision guarantees."""

    float_bits: Optional[int] = None
    rtol: Optional[float] = None
    atol: Optional[float] = None
    finite_only: bool = False
    scale: Optional[float] = None
    zero_point: Optional[int] = None
    quantization_scheme: Optional[str] = None

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {"finite_only": self.finite_only}
        if self.float_bits is not None:
            d["float_bits"] = self.float_bits
        if self.rtol is not None:
            d["rtol"] = self.rtol
        if self.atol is not None:
            d["atol"] = self.atol
        if self.scale is not None:
            d["scale"] = self.scale
        if self.zero_point is not None:
            d["zero_point"] = self.zero_point
        if self.quantization_scheme is not None:
            d["quantization_scheme"] = self.quantization_scheme
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "NumericalPrecision":
        if not d:
            return cls()
        return cls(
            float_bits=d.get("float_bits"),
            rtol=d.get("rtol"),
            atol=d.get("atol"),
            finite_only=bool(d.get("finite_only", False)),
            scale=d.get("scale"),
            zero_point=d.get("zero_point"),
            quantization_scheme=d.get("quantization_scheme"),
        )

    @classmethod
    def from_dtype(cls, dtype: str) -> "NumericalPrecision":
        bits_map = {
            "float16": 16,
            "float32": 32,
            "float64": 64,
            "complex64": 32,
            "complex128": 64,
        }
        return cls(float_bits=bits_map.get(dtype))


@dataclass
class TensorDescriptorV03:
    """Canonical versioned tensor descriptor (compiler interop contract)."""

    schema_id: str = CONTRACT_SCHEMA_ID
    schema_version: str = CONTRACT_SCHEMA_VERSION
    dtype: str = "float32"
    shape: Tuple[int, ...] = ()
    strides: Optional[Tuple[int, ...]] = None
    layout: str = LAYOUT_C
    device: DeviceRef = field(default_factory=DeviceRef)
    semantic: SemanticIdentity = field(default_factory=SemanticIdentity)
    precision: NumericalPrecision = field(default_factory=NumericalPrecision)
    complex_repr: Optional[ComplexRepresentation] = None
    content_hash: str = ""
    byte_size: Optional[int] = None
    lineage_ref: Optional[Dict[str, Any]] = None
    evidence_refs: List[Dict[str, Any]] = field(default_factory=list)
    software_id: str = ""
    extras: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.shape, list):
            object.__setattr__(self, "shape", tuple(int(x) for x in self.shape))
        if self.strides is not None and isinstance(self.strides, list):
            object.__setattr__(self, "strides", tuple(int(x) for x in self.strides))
        if isinstance(self.device, dict):
            object.__setattr__(self, "device", DeviceRef.from_dict(self.device))
        if isinstance(self.semantic, dict):
            object.__setattr__(self, "semantic", SemanticIdentity.from_dict(self.semantic))
        if isinstance(self.precision, dict):
            object.__setattr__(self, "precision", NumericalPrecision.from_dict(self.precision))
        if isinstance(self.complex_repr, dict):
            object.__setattr__(
                self, "complex_repr", ComplexRepresentation.from_dict(self.complex_repr)
            )

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def element_count(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n if self.shape else 0

    @property
    def is_complex(self) -> bool:
        return self.dtype in COMPLEX_DTYPES

    def to_dict(self) -> dict:
        d: Dict[str, Any] = {
            "schema_id": self.schema_id,
            "schema_version": self.schema_version,
            "dtype": self.dtype,
            "shape": list(self.shape),
            "layout": self.layout,
            "device": self.device.to_dict(),
            "semantic": self.semantic.to_dict(),
            "precision": self.precision.to_dict(),
            "content_hash": self.content_hash,
            "software_id": self.software_id,
        }
        if self.strides is not None:
            d["strides"] = list(self.strides)
        if self.complex_repr is not None:
            d["complex_repr"] = self.complex_repr.to_dict()
        if self.byte_size is not None:
            d["byte_size"] = self.byte_size
        if self.lineage_ref is not None:
            d["lineage_ref"] = dict(self.lineage_ref)
        if self.evidence_refs:
            d["evidence_refs"] = list(self.evidence_refs)
        if self.extras:
            d["extras"] = dict(self.extras)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TensorDescriptorV03":
        shape = d.get("shape") or ()
        if isinstance(shape, list):
            shape = tuple(int(x) for x in shape)
        strides = d.get("strides")
        if isinstance(strides, list):
            strides = tuple(int(x) for x in strides)
        return cls(
            schema_id=str(d.get("schema_id") or CONTRACT_SCHEMA_ID),
            schema_version=str(d.get("schema_version") or CONTRACT_SCHEMA_VERSION),
            dtype=str(d.get("dtype") or "float32"),
            shape=shape,
            strides=strides,
            layout=str(d.get("layout") or LAYOUT_C),
            device=DeviceRef.from_dict(d.get("device")),
            semantic=SemanticIdentity.from_dict(d.get("semantic")),
            precision=NumericalPrecision.from_dict(d.get("precision")),
            complex_repr=ComplexRepresentation.from_dict(d.get("complex_repr")),
            content_hash=str(d.get("content_hash") or ""),
            byte_size=d.get("byte_size"),
            lineage_ref=dict(d["lineage_ref"]) if d.get("lineage_ref") else None,
            evidence_refs=list(d.get("evidence_refs") or []),
            software_id=str(d.get("software_id") or ""),
            extras=dict(d.get("extras") or {}),
        )


def _infer_layout_and_strides(shape: Sequence[int], strides: Optional[Sequence[int]]) -> Tuple[str, Optional[Tuple[int, ...]]]:
    if not shape:
        return LAYOUT_C, None
    if strides is None:
        return LAYOUT_C, None
    strides_t = tuple(int(x) for x in strides)
    c_expected = []
    acc = 1
    for s in reversed(shape):
        c_expected.append(acc)
        acc *= int(s)
    c_expected = tuple(reversed(c_expected))
    if strides_t == c_expected:
        return LAYOUT_C, strides_t
    f_expected = []
    acc = 1
    for s in shape:
        f_expected.append(acc)
        acc *= int(s)
    f_expected = tuple(f_expected)
    if strides_t == f_expected:
        return LAYOUT_F, strides_t
    return LAYOUT_STRIDED, strides_t


def build_descriptor_v03(
    *,
    dtype: str,
    shape: Sequence[int],
    strides: Optional[Sequence[int]] = None,
    layout: Optional[str] = None,
    device: Optional[Union[DeviceRef, dict]] = None,
    semantic: Optional[Union[SemanticIdentity, dict]] = None,
    precision: Optional[Union[NumericalPrecision, dict]] = None,
    complex_repr: Optional[Union[ComplexRepresentation, dict]] = None,
    content_hash: str = "",
    byte_size: Optional[int] = None,
    lineage_ref: Optional[Dict[str, Any]] = None,
    evidence_refs: Optional[List[Dict[str, Any]]] = None,
    software_id: str = "",
    extras: Optional[Dict[str, Any]] = None,
) -> TensorDescriptorV03:
    """Construct a TensorDescriptorV03 from explicit fields."""
    shape_t = tuple(int(x) for x in shape)
    if layout is None:
        layout, strides_t = _infer_layout_and_strides(shape_t, strides)
    else:
        strides_t = tuple(int(x) for x in strides) if strides is not None else None

    if isinstance(device, dict):
        device = DeviceRef.from_dict(device)
    device = device or DeviceRef()

    if isinstance(semantic, dict):
        semantic = SemanticIdentity.from_dict(semantic)
    semantic = semantic or SemanticIdentity()

    if isinstance(precision, dict):
        precision = NumericalPrecision.from_dict(precision)
    if precision is None:
        precision = NumericalPrecision.from_dtype(dtype)

    if isinstance(complex_repr, dict):
        complex_repr = ComplexRepresentation.from_dict(complex_repr)
    if complex_repr is None and dtype in COMPLEX_DTYPES:
        complex_repr = ComplexRepresentation.for_dtype(dtype)

    return TensorDescriptorV03(
        schema_id=CONTRACT_SCHEMA_ID,
        schema_version=CONTRACT_SCHEMA_VERSION,
        dtype=dtype,
        shape=shape_t,
        strides=strides_t,
        layout=layout or LAYOUT_C,
        device=device,
        semantic=semantic,
        precision=precision,
        complex_repr=complex_repr,
        content_hash=content_hash,
        byte_size=byte_size,
        lineage_ref=lineage_ref,
        evidence_refs=list(evidence_refs or []),
        software_id=software_id,
        extras=dict(extras or {}),
    )


def descriptor_from_numpy(
    arr,
    *,
    semantic: Optional[SemanticIdentity] = None,
    device: Optional[DeviceRef] = None,
    software_id: str = "",
    lineage_ref: Optional[Dict[str, Any]] = None,
    evidence_refs: Optional[List[Dict[str, Any]]] = None,
    extras: Optional[Dict[str, Any]] = None,
) -> TensorDescriptorV03:
    """Build TensorDescriptorV03 from a NumPy array (reference implementation)."""
    import numpy as np
    from .serialization_v03 import content_identity

    arr = np.asanyarray(arr)
    dtype = str(arr.dtype)
    if dtype.startswith("<") or dtype.startswith(">") or dtype.startswith("|"):
        dtype = str(np.dtype(dtype).name)

    shape = tuple(int(s) for s in arr.shape)
    itemsize = max(arr.itemsize, 1)
    elem_strides = tuple(int(s // itemsize) for s in arr.strides) if arr.ndim else None

    if arr.flags["C_CONTIGUOUS"]:
        layout = LAYOUT_C
    elif arr.flags["F_CONTIGUOUS"]:
        layout = LAYOUT_F
    else:
        layout = LAYOUT_STRIDED

    complex_repr = None
    if dtype in COMPLEX_DTYPES:
        complex_repr = ComplexRepresentation.for_dtype(dtype)

    precision = NumericalPrecision.from_dtype(dtype)
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
        precision = NumericalPrecision(
            float_bits=precision.float_bits,
            finite_only=bool(np.isfinite(arr).all()) if arr.size else True,
        )

    ch = content_identity(arr, dtype=dtype, shape=shape, layout=layout)

    return build_descriptor_v03(
        dtype=dtype,
        shape=shape,
        strides=elem_strides,
        layout=layout,
        device=device or DeviceRef(kind=DEVICE_CPU),
        semantic=semantic,
        precision=precision,
        complex_repr=complex_repr,
        content_hash=ch,
        byte_size=int(arr.nbytes),
        lineage_ref=lineage_ref,
        evidence_refs=evidence_refs,
        software_id=software_id,
        extras=extras,
    )
