"""Tests for TensorGate Compiler Interoperability Contract v0.3."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tensorgate.contract import (
    CONTRACT_SCHEMA_ID,
    CONTRACT_SCHEMA_VERSION,
    TensorDescriptorV03,
    ComplexRepresentation,
    DeviceRef,
    SemanticIdentity,
    NumericalPrecision,
    build_descriptor_v03,
    descriptor_from_numpy,
    canonical_json,
    content_identity,
    serialize_descriptor,
    deserialize_descriptor,
    descriptor_content_hash,
    ConversionAuthorization,
    ConversionReceipt,
    check_descriptor_compatibility,
    plan_conversion,
    apply_conversion,
    reject_lossy_unless_authorized,
    validate_descriptor,
    validate_shape_strides,
    validate_complex_representation,
)
from tensorgate.errors import CompatibilityError, ValidationError

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "compiler_interop_v0.3"
SCHEMA = ROOT / "schemas" / "tensorgate.compiler_interop.v0.3.schema.json"


def test_schema_constants():
    assert CONTRACT_SCHEMA_ID == "tensorgate.compiler_interop"
    assert CONTRACT_SCHEMA_VERSION == "0.3.0"


def test_canonical_identity_reproducibility():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    d1 = descriptor_from_numpy(a, software_id="tensorgate/0.3.0")
    d2 = descriptor_from_numpy(a.copy(), software_id="tensorgate/0.3.0")
    assert d1.content_hash == d2.content_hash
    assert len(d1.content_hash) == 64
    s1 = serialize_descriptor(d1)
    s2 = serialize_descriptor(d2)
    assert s1 == s2


def test_descriptor_serialization_round_trip():
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    d1 = descriptor_from_numpy(a, software_id="tensorgate/0.3.0")
    text = serialize_descriptor(d1)
    d2 = deserialize_descriptor(text)
    assert d2.to_dict() == d1.to_dict()
    assert serialize_descriptor(d2) == text


def test_content_identity_stability():
    a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float64)
    h1 = content_identity(a, dtype="float64", shape=a.shape, layout="C")
    h2 = content_identity(a.copy(), dtype="float64", shape=a.shape, layout="C")
    assert h1 == h2
    assert len(h1) == 64
    b = a + 1.0
    h3 = content_identity(b, dtype="float64", shape=b.shape, layout="C")
    assert h1 != h3


def test_complex64_round_trip():
    rng = np.random.default_rng(0)
    c = (rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))).astype(np.complex64)
    d = descriptor_from_numpy(
        c,
        semantic=SemanticIdentity(domain="su3_gauge", role="link"),
        software_id="tensorgate/0.3.0",
    )
    validate_descriptor(d)
    assert d.is_complex
    assert d.complex_repr is not None
    assert d.complex_repr.storage == "native"
    assert d.complex_repr.imag_byte_offset == 4
    text = serialize_descriptor(d)
    d2 = deserialize_descriptor(text)
    assert d2.dtype == "complex64"
    assert d2.shape == (4, 4)
    assert d2.content_hash == d.content_hash
    assert d2.complex_repr.storage == "native"


def test_complex128_round_trip():
    c = np.zeros((2, 2), dtype=np.complex128)
    c[0, 0] = 1.0 + 2.0j
    d = descriptor_from_numpy(c, software_id="tensorgate/0.3.0")
    validate_descriptor(d)
    assert d.complex_repr.imag_byte_offset == 8
    d2 = deserialize_descriptor(serialize_descriptor(d))
    assert d2.content_hash == d.content_hash
    assert d2.dtype == "complex128"


def test_complex_representation_validation():
    with pytest.raises(ValidationError):
        validate_complex_representation("complex64", None)
    validate_complex_representation(
        "complex64", ComplexRepresentation(storage="native", imag_byte_offset=4)
    )
    with pytest.raises(ValidationError):
        validate_complex_representation(
            "complex64", ComplexRepresentation(storage="bogus")
        )


def test_shape_stride_consistency():
    validate_shape_strides((2, 3), (3, 1), "C")
    with pytest.raises(ValidationError):
        validate_shape_strides((2, -1), None, "C")
    with pytest.raises(ValidationError):
        validate_shape_strides((2, 3), (1,), "C")
    with pytest.raises(ValidationError):
        validate_shape_strides((2, 3), (3, -1), "C")


def test_unauthorized_lossy_conversion_rejection():
    src = build_descriptor_v03(
        dtype="float64",
        shape=(4,),
        layout="C",
        content_hash="a" * 64,
        software_id="tensorgate/0.3.0",
    )
    tgt = build_descriptor_v03(
        dtype="float32",
        shape=(4,),
        layout="C",
        content_hash="b" * 64,
        software_id="tensorgate/0.3.0",
    )
    receipt = check_descriptor_compatibility(src, tgt)
    assert receipt.rejected
    assert receipt.lossy
    assert any("lossy" in i or "authorization" in i for i in receipt.issues)

    with pytest.raises(CompatibilityError):
        reject_lossy_unless_authorized(src, tgt)

    auth = ConversionAuthorization(allow_lossy_dtype=True)
    receipt2 = reject_lossy_unless_authorized(src, tgt, authorization=auth)
    assert not receipt2.rejected
    out, receipt3 = apply_conversion(src, tgt, authorization=auth)
    assert out.dtype == "float32"
    assert not receipt3.rejected


def test_layout_change_requires_authorization():
    src = build_descriptor_v03(dtype="float32", shape=(2, 3), layout="C", content_hash="c" * 64)
    tgt = build_descriptor_v03(dtype="float32", shape=(2, 3), layout="F", content_hash="d" * 64)
    receipt = check_descriptor_compatibility(src, tgt)
    assert receipt.rejected
    auth = ConversionAuthorization(allow_layout_change=True)
    receipt2 = check_descriptor_compatibility(src, tgt, authorization=auth)
    assert not receipt2.rejected


def test_shape_mismatch_hard_reject():
    src = build_descriptor_v03(dtype="float32", shape=(2, 3), layout="C", content_hash="e" * 64)
    tgt = build_descriptor_v03(dtype="float32", shape=(3, 2), layout="C", content_hash="f" * 64)
    receipt = check_descriptor_compatibility(src, tgt)
    assert receipt.rejected
    assert any("shape" in i for i in receipt.issues)
    with pytest.raises(CompatibilityError):
        reject_lossy_unless_authorized(
            src, tgt, authorization=ConversionAuthorization(allow_lossy_dtype=True)
        )


def test_schema_version_compatibility():
    d = build_descriptor_v03(dtype="float32", shape=(1,), layout="C", content_hash="1" * 64)
    validate_descriptor(d)
    # Accept 0.3.x patch versions (aligned with JSON Schema pattern ^0.3.N$)
    ok_patch = TensorDescriptorV03.from_dict({**d.to_dict(), "schema_version": "0.3.1"})
    validate_descriptor(ok_patch)
    # Reject unsupported major/minor versions
    for bad_ver in ("1.0.0", "0.2.0", "0.4.0", "0.3", "3.0.0"):
        bad = TensorDescriptorV03.from_dict({**d.to_dict(), "schema_version": bad_ver})
        with pytest.raises(ValidationError):
            validate_descriptor(bad)
    bad_id = TensorDescriptorV03.from_dict({**d.to_dict(), "schema_id": "other"})
    with pytest.raises(ValidationError):
        validate_descriptor(bad_id)


def test_golden_fixture_hash_consistency():
    """Require exact 64-char SHA-256 equality between manifest and fixtures."""
    assert FIXTURES.is_dir()
    manifest = json.loads((FIXTURES / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema_id"] == CONTRACT_SCHEMA_ID
    assert manifest["schema_version"] == CONTRACT_SCHEMA_VERSION
    for name, meta in manifest["fixtures"].items():
        path = FIXTURES / meta["file"]
        assert path.exists(), path
        raw = path.read_text(encoding="utf-8").strip()
        data = json.loads(raw)
        assert data["schema_id"] == CONTRACT_SCHEMA_ID
        desc = TensorDescriptorV03.from_dict(data)
        validate_descriptor(desc)
        assert serialize_descriptor(desc) == raw
        # Exact identity: full 64-character SHA-256, no prefix-only match
        mhash = meta.get("content_hash") or ""
        dhash = desc.content_hash or data.get("content_hash") or ""
        assert len(mhash) == 64, f"{name}: manifest content_hash must be 64 hex chars"
        assert len(dhash) == 64, f"{name}: fixture content_hash must be 64 hex chars"
        assert mhash == dhash, f"{name}: manifest hash != fixture hash"
        assert all(c in "0123456789abcdef" for c in mhash.lower())


def test_json_schema_validates_every_golden_fixture():
    """Validate every golden fixture with the published JSON Schema (jsonschema lib)."""
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_id"]["const"] == CONTRACT_SCHEMA_ID
    try:
        validator_cls = jsonschema.validators.Draft202012Validator
    except AttributeError:
        validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)

    for path in sorted(FIXTURES.glob("*.json")):
        if path.name == "MANIFEST.json":
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        errors = sorted(validator.iter_errors(data), key=lambda e: list(e.path))
        assert not errors, f"{path.name} failed JSON Schema: " + "; ".join(
            e.message for e in errors
        )
        validate_descriptor(TensorDescriptorV03.from_dict(data))
        if data.get("content_hash"):
            assert len(data["content_hash"]) == 64


def test_python_and_json_schema_version_equivalence():
    """Python and JSON Schema validators must accept/reject the same versions."""
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    try:
        validator_cls = jsonschema.validators.Draft202012Validator
    except AttributeError:
        validator_cls = jsonschema.validators.validator_for(schema)
    validator = validator_cls(schema)

    base = {
        "schema_id": CONTRACT_SCHEMA_ID,
        "schema_version": "0.3.0",
        "dtype": "float32",
        "shape": [1],
        "layout": "C",
    }
    for ver in ("0.3.0", "0.3.1", "0.3.99"):
        obj = {**base, "schema_version": ver}
        assert not list(validator.iter_errors(obj)), ver
        validate_descriptor(TensorDescriptorV03.from_dict(obj))
    for ver in ("0.2.0", "0.4.0", "1.0.0", "0.3", "v0.3.0"):
        obj = {**base, "schema_version": ver}
        schema_errors = list(validator.iter_errors(obj))
        assert schema_errors, f"JSON Schema should reject {ver}"
        with pytest.raises(ValidationError):
            validate_descriptor(TensorDescriptorV03.from_dict(obj))


def test_golden_complex64_fixture_su3():
    path = FIXTURES / "complex64_su3_link.json"
    desc = deserialize_descriptor(path.read_text(encoding="utf-8").strip())
    assert desc.dtype == "complex64"
    assert desc.semantic.domain == "su3_gauge"
    assert desc.complex_repr is not None
    validate_descriptor(desc)


def test_descriptor_content_hash_stable():
    d = build_descriptor_v03(
        dtype="float32",
        shape=(2, 2),
        layout="C",
        software_id="tensorgate/0.3.0",
    )
    h1 = descriptor_content_hash(d)
    h2 = descriptor_content_hash(d)
    assert h1 == h2
    d2 = build_descriptor_v03(
        dtype="float32",
        shape=(2, 2),
        layout="F",
        software_id="tensorgate/0.3.0",
    )
    assert descriptor_content_hash(d2) != h1


def test_legacy_api_still_imports():
    from tensorgate import (
        TensorDescriptor,
        analyze,
        build_lineage,
        check_compatibility,
        save_tensor,
        load_tensor,
        LatentStateSpec,
    )
    x = np.zeros((2, 2), dtype=np.float32)
    desc = analyze(x)
    assert desc.dtype == "float32"
    assert desc.content_hash


def test_plan_conversion_alias():
    src = build_descriptor_v03(dtype="float32", shape=(1,), layout="C", content_hash="a" * 64)
    tgt = build_descriptor_v03(dtype="float32", shape=(1,), layout="C", content_hash="a" * 64)
    r = plan_conversion(src, tgt)
    assert not r.rejected
    assert isinstance(r, ConversionReceipt)


def test_schema_file_exists():
    assert SCHEMA.is_file()
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    assert schema["properties"]["schema_id"]["const"] == CONTRACT_SCHEMA_ID


def test_docs_link_target_exists():
    docs = ROOT / "docs" / "COMPILER_INTEROPERABILITY_V0.3.md"
    assert docs.is_file(), "README links to docs/COMPILER_INTEROPERABILITY_V0.3.md"
