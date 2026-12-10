"""Constants for the TensorGate Compiler Interoperability Contract v0.3."""

from __future__ import annotations

CONTRACT_SCHEMA_ID = "tensorgate.compiler_interop"
CONTRACT_SCHEMA_VERSION = "0.3.0"

# Canonical dtype strings (numpy-compatible, language-neutral).
SUPPORTED_DTYPES = frozenset(
    {
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)

COMPLEX_DTYPES = frozenset({"complex64", "complex128"})

# (source, target) pairs that are lossy (precision or range reduction).
LOSSY_DTYPE_CONVERSIONS = frozenset(
    {
        ("float64", "float32"),
        ("float64", "float16"),
        ("float32", "float16"),
        ("complex128", "complex64"),
        ("complex128", "float64"),
        ("complex128", "float32"),
        ("complex64", "float32"),
        ("complex64", "float16"),
        ("float64", "int64"),
        ("float64", "int32"),
        ("float32", "int32"),
        ("float32", "int16"),
        ("float32", "int8"),
        ("float64", "uint64"),
        ("float32", "uint32"),
        ("int64", "int32"),
        ("int64", "int16"),
        ("int32", "int16"),
        ("int32", "int8"),
        ("int16", "int8"),
        ("uint64", "uint32"),
        ("uint32", "uint16"),
        ("uint16", "uint8"),
    }
)

# Layout tokens (language-neutral).
LAYOUT_C = "C"
LAYOUT_F = "F"
LAYOUT_STRIDED = "strided"
LAYOUT_UNKNOWN = "unknown"

# Complex storage conventions suitable for SU(3) gauge-field workloads.
COMPLEX_STORAGE_INTERLEAVED = "interleaved"  # [re, im, re, im, ...]
COMPLEX_STORAGE_SEPARATE = "separate"  # two real arrays (real, imag)
COMPLEX_STORAGE_NATIVE = "native"  # platform complex type as contiguous pairs

# Device kind tokens.
DEVICE_CPU = "cpu"
DEVICE_CUDA = "cuda"
DEVICE_ROCM = "rocm"
DEVICE_METAL = "metal"
DEVICE_TPU = "tpu"
DEVICE_UNKNOWN = "unknown"
