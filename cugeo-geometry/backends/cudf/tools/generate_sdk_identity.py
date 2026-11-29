#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the build-bound identity of the loaded cugeo-geometry-cuda SDK.

The outputs are the public `native_authority.h` (provider/profile names and
the SDK context policy, the same in every build) and the private
`native_authority_data.cpp`, which defines `cuda_sdk_identity()` of
`src/native_authority_data.hpp`: component digest, qualification digest,
implementation and capability snapshot.  native_authority.cpp checks the
loaded SDK against them at context creation.  Of these outputs only that source
changes text with the SDK build; the build identity, generated elsewhere, also
covers the SDK and recompiles the identity sources.  Each output is replaced
only when its bytes change, so an unchanged output keeps its timestamp and
recompiles none of its includers.  Nothing here admits or rejects programs.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import re
import struct
import tempfile
from pathlib import Path

PROVIDER = 1
PROFILE = 1
QUALIFICATION = 1
PROVIDER_NAME = "cuda-cpp"
PROFILE_NAME = "postgis:3.6.4:geometry:xy"
CAPABILITY_LIMIT = 1024
IMPLEMENTATION_LIMIT = 1024
BUILD_CONTRACT_LIMIT = 1_048_576
# CugeoGeometryCuda context policy passed to cugeo_geometry_cuda_context_create.
POINT_TILE_LIMIT = 4096
WORK_PER_LAUNCH = 128
HOST_NONE_SENTINEL = 1


def verify_capability_contract(path: Path, build_contract: bytes) -> None:
    contract = json.loads(build_contract)
    if (not isinstance(contract, dict) or
            contract.get("profile") != PROFILE_NAME or
            contract.get("qualification_status") != "implemented-unqualified"):
        raise ValueError("CugeoGeometryCuda build contract has the wrong profile or status")
    sources = contract.get("sources")
    expected_sha = sources.get("contracts/capabilities.json") if isinstance(sources, dict) else None
    if not isinstance(expected_sha, str) or hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
        raise ValueError("CugeoGeometryCuda capability contract differs from the DSO-bound source")


class Diagnostic(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("status", ctypes.c_int32),
        ("provider", ctypes.c_uint32),
        ("message", ctypes.c_char * 256),
        ("reserved", ctypes.c_uint64 * 2),
    ]


class BuildInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("provider", ctypes.c_uint32),
        ("profile", ctypes.c_uint32),
        ("qualification", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("implementation", ctypes.c_void_p),
        ("build_contract_json", ctypes.c_void_p),
        ("reserved", ctypes.c_uint64 * 4),
    ]


class Capability(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("provider", ctypes.c_uint32),
        ("profile", ctypes.c_uint32),
        ("operation", ctypes.c_uint32),
        ("left_geometry", ctypes.c_uint32),
        ("right_geometry", ctypes.c_uint32),
        ("result_kind", ctypes.c_uint32),
        ("qualification", ctypes.c_uint32),
        ("reserved0", ctypes.c_uint32),
        ("reserved", ctypes.c_uint64 * 4),
    ]


def diagnostic() -> Diagnostic:
    value = Diagnostic()
    value.struct_size = ctypes.sizeof(Diagnostic)
    return value


def checked_c_string(pointer: int | None, limit: int, label: str) -> bytes:
    if not pointer:
        raise ValueError(f"{label} is null")
    libc = ctypes.CDLL(None)
    libc.strnlen.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.strnlen.restype = ctypes.c_size_t
    length = int(libc.strnlen(pointer, limit + 1))
    if length == 0 or length > limit:
        raise ValueError(f"{label} length is outside 1..{limit}")
    value = ctypes.string_at(pointer, length)
    value.decode("utf-8")
    return value


def inspect_sdk(path: Path, expected_digest: str) -> tuple[bytes, bytes, list[tuple[int, ...]]]:
    if re.fullmatch(r"[0-9a-f]{64}", expected_digest) is None:
        raise ValueError("invalid expected SDK contract digest")
    library = ctypes.CDLL(str(path))
    library.cugeo_geometry_cuda_contract_digest.argtypes = []
    library.cugeo_geometry_cuda_contract_digest.restype = ctypes.c_void_p
    actual = checked_c_string(library.cugeo_geometry_cuda_contract_digest(), 64, "SDK contract digest")
    if actual != expected_digest.encode("ascii"):
        raise ValueError("SDK public contract mismatch")
    library.cugeo_geometry_cuda_build_info.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(BuildInfo),
        ctypes.POINTER(Diagnostic),
    ]
    library.cugeo_geometry_cuda_build_info.restype = ctypes.c_int32
    library.cugeo_geometry_cuda_capabilities.argtypes = [
        ctypes.c_uint32,
        ctypes.POINTER(Capability),
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(Diagnostic),
    ]
    library.cugeo_geometry_cuda_capabilities.restype = ctypes.c_int32

    info = BuildInfo()
    info.struct_size = ctypes.sizeof(BuildInfo)
    diag = diagnostic()
    status = library.cugeo_geometry_cuda_build_info(PROVIDER, ctypes.byref(info), ctypes.byref(diag))
    if status != 0:
        raise ValueError(f"cugeo_geometry_cuda_build_info failed with status {status}")
    if (info.provider, info.profile, info.qualification, info.reserved0) != (
        PROVIDER,
        PROFILE,
        QUALIFICATION,
        0,
    ) or any(info.reserved):
        raise ValueError("cugeo-geometry-cuda build info does not match the expected provider/profile")
    implementation = checked_c_string(info.implementation, IMPLEMENTATION_LIMIT, "implementation")
    contract = checked_c_string(
        info.build_contract_json, BUILD_CONTRACT_LIMIT, "build contract"
    )

    count = ctypes.c_uint64()
    diag = diagnostic()
    status = library.cugeo_geometry_cuda_capabilities(PROVIDER, None, 0, ctypes.byref(count), ctypes.byref(diag))
    if status != 0 or count.value == 0 or count.value > CAPABILITY_LIMIT:
        raise ValueError(f"invalid capability count/status {count.value}/{status}")
    array_type = Capability * count.value
    values = array_type()
    for value in values:
        value.struct_size = ctypes.sizeof(Capability)
    returned = ctypes.c_uint64()
    diag = diagnostic()
    status = library.cugeo_geometry_cuda_capabilities(
        PROVIDER, values, count.value, ctypes.byref(returned), ctypes.byref(diag)
    )
    if status != 0 or returned.value != count.value:
        raise ValueError(f"capability fill failed with status/count {status}/{returned.value}")
    tuples: list[tuple[int, ...]] = []
    for value in values:
        if (
            value.struct_size != ctypes.sizeof(Capability)
            or value.reserved0 != 0
            or any(value.reserved)
        ):
            raise ValueError("capability ABI/reserved mismatch")
        item = (
            value.provider,
            value.profile,
            value.operation,
            value.left_geometry,
            value.right_geometry,
            value.result_kind,
            value.qualification,
        )
        if item[0:2] != (PROVIDER, PROFILE) or item[-1] != QUALIFICATION:
            raise ValueError("capability provider/profile/qualification mismatch")
        tuples.append(item)
    if len(set(tuples)) != len(tuples):
        raise ValueError("duplicate capability tuple")
    return implementation, contract, tuples


def qualification_stream(
    component_digest: bytes,
    implementation: bytes,
    contract: bytes,
    capabilities: list[tuple[int, ...]],
) -> bytes:
    result = bytearray(b"cugeo-geometry-cudf/spatial-qualification\0")
    result.extend(component_digest)
    result.extend(struct.pack("<III", PROVIDER, PROFILE, QUALIFICATION))
    result.extend(struct.pack("<Q", len(implementation)))
    result.extend(implementation)
    result.extend(struct.pack("<Q", len(contract)))
    result.extend(contract)
    result.extend(struct.pack("<Q", len(capabilities)))
    for item in capabilities:
        result.extend(struct.pack("<IIIIIII", *item))
    return bytes(result)


def cpp_byte_list(value: bytes) -> str:
    return "{{" + ",".join(f"0x{byte:02x}" for byte in value) + "}}"


def write_if_changed(path: Path, text: str) -> None:
    """Make `path` hold `text`, replacing it only when its bytes differ.

    The text goes to a temporary file in the same directory, which is renamed
    over `path` when the bytes differ and removed when they match, so a reader
    never sees a partial file and an unchanged `path` keeps its timestamp.
    """
    data = text.encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(data)
        if path.is_file() and path.read_bytes() == data:
            os.unlink(temporary)
        else:
            mask = os.umask(0)
            os.umask(mask)
            os.chmod(temporary, 0o666 & ~mask)
            os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.unlink(temporary)
        raise


def write_outputs(
    header: Path,
    source: Path,
    component_hex: str,
    implementation: bytes,
    contract: bytes,
    capabilities: list[tuple[int, ...]],
) -> None:
    component = bytes.fromhex(component_hex)
    if len(component) != 32:
        raise ValueError("spatial component digest must contain 32 bytes")
    qdigest = hashlib.sha256(
        qualification_stream(component, implementation, contract, capabilities)
    ).digest()

    public = f"""#ifndef CUGEO_GEOMETRY_CUDF_NATIVE_AUTHORITY_H
#define CUGEO_GEOMETRY_CUDF_NATIVE_AUTHORITY_H
#include <stdint.h>
#define CUGEO_GEOMETRY_CUDF_NATIVE_PROVIDER \"{PROVIDER_NAME}\"
#define CUGEO_GEOMETRY_CUDF_NATIVE_PROFILE \"{PROFILE_NAME}\"
#define CUGEO_GEOMETRY_CUDF_NATIVE_QUALIFICATION_STATE 1u
#define CUGEO_GEOMETRY_CUDF_NATIVE_POINT_TILE_LIMIT UINT64_C({POINT_TILE_LIMIT})
#define CUGEO_GEOMETRY_CUDF_NATIVE_WORK_PER_LAUNCH UINT64_C({WORK_PER_LAUNCH})
#define CUGEO_GEOMETRY_CUDF_NATIVE_HOST_NONE_SENTINEL UINT64_C({HOST_NONE_SENTINEL})
#endif
"""
    cap_flat = bytes().join(struct.pack("<IIIIIII", *item) for item in capabilities)
    source_text = f"""#include "native_authority_data.hpp"

namespace cugeo::geometry::cudf::detail::generated {{
namespace {{
constexpr std::array<std::uint8_t, {len(implementation)}> kImplementation{cpp_byte_list(implementation)};
constexpr std::array<std::uint8_t, {len(cap_flat)}> kCapabilitiesLe{cpp_byte_list(cap_flat)};
constexpr CudaSdkIdentity kIdentity{{
    {cpp_byte_list(component)},
    {cpp_byte_list(qdigest)},
    kImplementation,
    kCapabilitiesLe,
    {len(capabilities)}}};
}}  // namespace

CudaSdkIdentity const& cuda_sdk_identity() noexcept {{ return kIdentity; }}

}}  // namespace cugeo::geometry::cudf::detail::generated
"""

    write_if_changed(header, public)
    write_if_changed(source, source_text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expected-contract-digest", required=True)
    parser.add_argument("--spatial-library", type=Path, required=True)
    parser.add_argument("--spatial-capabilities", type=Path, required=True)
    parser.add_argument("--spatial-component-digest", required=True)
    parser.add_argument("--header", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    implementation, contract, capabilities = inspect_sdk(
        args.spatial_library.resolve(), args.expected_contract_digest)
    verify_capability_contract(args.spatial_capabilities.resolve(), contract)
    write_outputs(
        args.header,
        args.source,
        args.spatial_component_digest,
        implementation,
        contract,
        capabilities,
    )


if __name__ == "__main__":
    main()
