# TensorGate Compiler Interoperability Contract v0.3

**Status:** stable contract surface for BabelCompiler and MetaField  
**Schema ID:** `tensorgate.compiler_interop`  
**Schema Version:** `0.3.0`  
**JSON Schema:** [`schemas/tensorgate.compiler_interop.v0.3.schema.json`](../schemas/tensorgate.compiler_interop.v0.3.schema.json)  
**Golden fixtures:** [`fixtures/compiler_interop_v0.3/`](../fixtures/compiler_interop_v0.3/)

## Purpose

Define a **versioned, language-neutral tensor interchange contract** so that:

- **BabelCompiler** (Rust or other) can validate descriptors and reproduce canonical tensor identities **without importing Python**.
- **MetaField** can exchange tensors at numerical boundaries with explicit layout, device, semantic identity, and precision.
- Existing TensorGate Python APIs, latent-state representation, and provenance/lineage behaviour remain intact.

This contract is **not** an inference runtime and **not** a compiler implementation.

## Consumer contract (BabelCompiler / MetaField)

1. **Validate** incoming descriptor JSON against the published JSON Schema (or an equivalent hand-written validator in Rust).
2. **Reject** descriptors whose `schema_id` ≠ `tensorgate.compiler_interop` or whose major `schema_version` ≠ `0`.
3. **Reproduce identity** by hashing the same structural fields used by the Python reference (`content_hash` over payload bytes + dtype + shape + layout, or structural `descriptor_content_hash` when no payload is present).
4. **Never** silently change dtype, layout, strides, quantization, or complex storage. Lossy or layout-changing conversions require an explicit **ConversionAuthorization** and must emit a **ConversionReceipt**.
5. **Complex tensors** (`complex64` / `complex128`) **must** carry `complex_repr` (`native` | `interleaved` | `separate`). Default for SU(3) gauge-field workloads is `native` with `imag_byte_offset` 4 (complex64) or 8 (complex128).
6. **Lineage / evidence** fields (`lineage_ref`, `evidence_refs`) are opaque to the numerical layer; preserve them across boundary crossings.
7. Consume **golden fixtures** under `fixtures/compiler_interop_v0.3/*.json` as independent of Python — each file is a single line of canonical JSON (`sort_keys`, separators `,` `:`).

## TensorDescriptorV03 fields

| Field | Required | Notes |
|-------|----------|-------|
| `schema_id` | yes | `tensorgate.compiler_interop` |
| `schema_version` | yes | `0.3.x` |
| `dtype` | yes | See supported dtypes below |
| `shape` | yes | Non-negative integers; `[]` = scalar |
| `strides` | no | **Element** strides (not bytes); omit if contiguous |
| `layout` | yes | `C` \| `F` \| `strided` \| `unknown` |
| `device` | no | `{kind, index?, label?}` |
| `semantic` | no | Role / domain / names for MetaField |
| `precision` | no | Bits, tolerances, quant scale/zp |
| `complex_repr` | **yes if complex** | Storage convention |
| `content_hash` | recommended | 64-char hex SHA-256 |
| `byte_size` | no | Advisory |
| `lineage_ref` | no | Shared Evidence pointer |
| `evidence_refs` | no | Upstream evidence list |
| `software_id` | no | Producer id |
| `extras` | no | Extension bag |

### Supported dtypes

`bool`, `int8`–`int64`, `uint8`–`uint64`, `float16`, `float32`, `float64`, `complex64`, `complex128`.

### Complex representation (SU(3)-ready)

```json
{
  "storage": "native",
  "real_component": "real",
  "imag_component": "imag",
  "imag_byte_offset": 4
}
```

- `native` — platform complex as contiguous real/imag pairs (default).
- `interleaved` — explicit `[re, im, re, im, …]` in a real buffer.
- `separate` — two real tensors (real / imag components).

## Deterministic serialization

```text
canonical_json = JSON.stringify(obj, {sort_keys: true, separators: (',', ':')})
```

UTF-8 encoding. No insignificant whitespace. Golden fixtures are exactly this form.

## Content identity

Payload-aware hash (Python reference / Rust must match):

1. UTF-8 of `str(shape_tuple)`
2. UTF-8 of dtype string
3. UTF-8 of layout string
4. Contiguous **little-endian** array bytes
5. Optional `scale` / `zero_point` / `quantization` key-value fragments

Structural-only hash (`descriptor_content_hash`) hashes the descriptor JSON **with `content_hash` removed**.

## Compatibility and conversion receipts

```text
check_descriptor_compatibility(source, target, authorization?) -> ConversionReceipt
reject_lossy_unless_authorized(...)  # raises CompatibilityError if rejected
apply_conversion(...) -> (target_descriptor, receipt)
```

**Hard rejects (never authorized away):** shape / rank mismatch, unsupported dtype, schema major mismatch.

**Authorization required:** lossy dtype casts (e.g. float64→float32, complex128→complex64), layout changes, complex storage changes, precision/quantization changes.

Receipt fields: `operations`, `lossy`, `authorized`, `rejected`, `rejection_reason`, `issues`, source/target content hashes and schema versions.

## Python reference

```python
from tensorgate.contract import (
    descriptor_from_numpy,
    serialize_descriptor,
    validate_descriptor,
    check_descriptor_compatibility,
    ConversionAuthorization,
)

import numpy as np
x = np.zeros((2, 3), dtype=np.complex64)
d = descriptor_from_numpy(x, software_id="tensorgate/0.3.0")
validate_descriptor(d)
print(serialize_descriptor(d))
```

## Backward compatibility

- Legacy `tensorgate.descriptor.TensorDescriptor` and `analyze()` unchanged.
- Latent-state contract (`tensorgate.latent`) unchanged.
- Provenance / lineage (`tensorgate.lineage`, Shared Evidence) preserved; v0.3 descriptors can embed `lineage_ref` / `evidence_refs`.
- No silent dtype conversion, quantization, or layout changes in the interop path.
- No inference runtime or compiler code inside TensorGate.

## Rust consumer checklist

1. Parse fixture JSON with a standard JSON library.
2. Validate required fields + enum constraints (or load the JSON Schema).
3. For payload identity tests, hash little-endian contiguous bytes with the same field order as above.
4. Treat any conversion not listed as lossless + layout-identical as requiring an explicit authorization record.

## Tests

```bash
pytest tests/test_compiler_interop_v03.py -q
pytest -q   # full suite
```
