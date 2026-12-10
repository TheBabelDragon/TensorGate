"""Compatibility checks and explicit conversion receipts (v0.3).

No silent dtype conversion, quantization, or layout changes.
Unsupported or lossy conversions are rejected unless explicitly authorized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .constants import (
    CONTRACT_SCHEMA_ID,
    LOSSY_DTYPE_CONVERSIONS,
    SUPPORTED_DTYPES,
)
from .descriptor_v03 import TensorDescriptorV03
from .serialization_v03 import descriptor_content_hash
from ..errors import CompatibilityError


@dataclass
class ConversionAuthorization:
    """Explicit permission for a lossy or layout-changing conversion."""

    allow_lossy_dtype: bool = False
    allow_layout_change: bool = False
    allow_device_change: bool = True
    allow_precision_change: bool = False
    notes: str = ""

    def to_dict(self) -> dict:
        return {
            "allow_lossy_dtype": self.allow_lossy_dtype,
            "allow_layout_change": self.allow_layout_change,
            "allow_device_change": self.allow_device_change,
            "allow_precision_change": self.allow_precision_change,
            "notes": self.notes,
        }


@dataclass
class ConversionReceipt:
    """Record of a planned or applied conversion between descriptors."""

    source_schema_version: str
    target_schema_version: str
    source_content_hash: str
    target_content_hash: str
    operations: List[str] = field(default_factory=list)
    lossy: bool = False
    authorized: bool = False
    rejected: bool = False
    rejection_reason: str = ""
    issues: List[str] = field(default_factory=list)
    extras: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "source_schema_version": self.source_schema_version,
            "target_schema_version": self.target_schema_version,
            "source_content_hash": self.source_content_hash,
            "target_content_hash": self.target_content_hash,
            "operations": list(self.operations),
            "lossy": self.lossy,
            "authorized": self.authorized,
            "rejected": self.rejected,
            "rejection_reason": self.rejection_reason,
            "issues": list(self.issues),
            "extras": dict(self.extras),
        }


def _schema_major(version: str) -> int:
    try:
        return int(str(version).split(".")[0])
    except (ValueError, IndexError):
        return -1


def check_descriptor_compatibility(
    source: TensorDescriptorV03,
    target: TensorDescriptorV03,
    *,
    authorization: Optional[ConversionAuthorization] = None,
) -> ConversionReceipt:
    """Evaluate whether source can satisfy target without silent mutation."""
    auth = authorization or ConversionAuthorization()
    issues: List[str] = []
    operations: List[str] = []
    lossy = False

    if source.schema_id != target.schema_id and target.schema_id:
        issues.append(
            f"schema_id mismatch: source={source.schema_id!r} target={target.schema_id!r}"
        )
    src_major = _schema_major(source.schema_version)
    tgt_major = _schema_major(target.schema_version)
    if src_major != tgt_major and tgt_major >= 0:
        issues.append(
            f"schema major version mismatch: source={source.schema_version} "
            f"target={target.schema_version}"
        )

    if source.shape != target.shape:
        issues.append(f"shape mismatch: source={source.shape} target={target.shape}")
    if source.rank != target.rank:
        issues.append(f"rank mismatch: source={source.rank} target={target.rank}")

    if source.dtype != target.dtype:
        pair = (source.dtype, target.dtype)
        if pair in LOSSY_DTYPE_CONVERSIONS:
            lossy = True
            operations.append(f"dtype_cast:{source.dtype}->{target.dtype}")
            if not auth.allow_lossy_dtype:
                issues.append(
                    f"lossy dtype conversion requires authorization: "
                    f"{source.dtype} -> {target.dtype}"
                )
        elif source.dtype in SUPPORTED_DTYPES and target.dtype in SUPPORTED_DTYPES:
            operations.append(f"dtype_cast:{source.dtype}->{target.dtype}")
            lossy = True
            if not auth.allow_lossy_dtype:
                issues.append(
                    f"dtype conversion requires authorization: "
                    f"{source.dtype} -> {target.dtype}"
                )
        else:
            issues.append(
                f"unsupported dtype conversion: {source.dtype} -> {target.dtype}"
            )

    if source.layout != target.layout:
        operations.append(f"layout_change:{source.layout}->{target.layout}")
        if not auth.allow_layout_change:
            issues.append(
                f"layout change requires authorization: "
                f"{source.layout} -> {target.layout}"
            )

    if (
        source.strides is not None
        and target.strides is not None
        and source.strides != target.strides
        and source.layout == target.layout
    ):
        operations.append("stride_reinterpret")
        if not auth.allow_layout_change:
            issues.append("stride change requires layout-change authorization")

    if source.device.kind != target.device.kind or source.device.index != target.device.index:
        operations.append(
            f"device_change:{source.device.kind}:{source.device.index}"
            f"->{target.device.kind}:{target.device.index}"
        )
        if not auth.allow_device_change:
            issues.append("device change not authorized")

    if (
        source.precision.scale != target.precision.scale
        or source.precision.zero_point != target.precision.zero_point
        or source.precision.quantization_scheme != target.precision.quantization_scheme
    ):
        lossy = True
        operations.append("precision_or_quant_change")
        if not auth.allow_precision_change and not auth.allow_lossy_dtype:
            issues.append("precision/quantization change requires authorization")

    if source.is_complex or target.is_complex:
        src_cr = source.complex_repr
        tgt_cr = target.complex_repr
        if src_cr and tgt_cr and src_cr.storage != tgt_cr.storage:
            operations.append(f"complex_storage:{src_cr.storage}->{tgt_cr.storage}")
            if not auth.allow_layout_change:
                issues.append(
                    f"complex storage change requires authorization: "
                    f"{src_cr.storage} -> {tgt_cr.storage}"
                )

    rejected = bool(issues)
    reason = "; ".join(issues) if rejected else ""
    has_ops = bool(operations)
    authorized = (not rejected) and (
        (not has_ops)
        or (
            (not lossy or auth.allow_lossy_dtype)
            and (
                not any("layout" in o or "stride" in o or "complex_storage" in o for o in operations)
                or auth.allow_layout_change
            )
        )
    )

    return ConversionReceipt(
        source_schema_version=source.schema_version,
        target_schema_version=target.schema_version,
        source_content_hash=source.content_hash or descriptor_content_hash(source),
        target_content_hash=target.content_hash or descriptor_content_hash(target),
        operations=operations,
        lossy=lossy,
        authorized=authorized,
        rejected=rejected,
        rejection_reason=reason,
        issues=issues,
    )


def reject_lossy_unless_authorized(
    source: TensorDescriptorV03,
    target: TensorDescriptorV03,
    *,
    authorization: Optional[ConversionAuthorization] = None,
) -> ConversionReceipt:
    """Fail-closed gate: raise CompatibilityError on unauthorized conversion."""
    receipt = check_descriptor_compatibility(source, target, authorization=authorization)
    if receipt.rejected:
        raise CompatibilityError(receipt.rejection_reason or "conversion rejected")
    return receipt


def plan_conversion(
    source: TensorDescriptorV03,
    target: TensorDescriptorV03,
    *,
    authorization: Optional[ConversionAuthorization] = None,
) -> ConversionReceipt:
    """Alias for check_descriptor_compatibility (planning only)."""
    return check_descriptor_compatibility(source, target, authorization=authorization)


def apply_conversion(
    source: TensorDescriptorV03,
    target: TensorDescriptorV03,
    *,
    authorization: Optional[ConversionAuthorization] = None,
) -> Tuple[TensorDescriptorV03, ConversionReceipt]:
    """Validate authorization and return the target descriptor with a receipt.

    Does not transform array data — only the descriptor boundary.
    """
    receipt = reject_lossy_unless_authorized(
        source, target, authorization=authorization
    )
    out = TensorDescriptorV03.from_dict(target.to_dict())
    if not out.lineage_ref:
        out.lineage_ref = {
            "source_content_hash": source.content_hash or descriptor_content_hash(source),
            "source_schema_version": source.schema_version,
        }
    return out, receipt
