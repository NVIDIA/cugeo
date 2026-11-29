#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate normative JSON/native identity vectors, digest pins and Rust schemas."""

from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy
from pathlib import Path


SPDX_HEADER = (
    "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.\n"
    "// SPDX-License-Identifier: Apache-2.0\n"
)

COMPONENTS = (
    (1, "libcudf", ("library.realpath", "library.sha256", "cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (2, "rmm", ("library.realpath", "library.sha256", "cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (3, "cccl", ("cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (4, "cuda-runtime", ("cudart.realpath", "cudart.soname", "cudart.sha256", "cuda_driver_link.realpath", "cuda_driver_link.soname", "cuda_driver_link.sha256")),
    (5, "cuda-toolkit", ("root.realpath", "nvcc.realpath", "nvcc.sha256", "include.file_count", "include.tree_sha256")),
    (6, "cugeo-geometry-cuda", ("library.realpath", "library.soname", "library.sha256", "api.sha256", "include.file_count", "include.tree_sha256")),
    (7, "compiler-abi", (
        "c.realpath", "c.id", "c.version", "c.sha256",
        "cxx.realpath", "cxx.id", "cxx.version", "cxx.sha256",
        "cuda.realpath", "cuda.id", "cuda.version", "cuda.sha256",
        "cuda_host.realpath", "cuda_host.id", "cuda_host.version", "cuda_host.sha256",
        "linker.realpath", "linker.sha256", "ar.realpath", "ar.sha256",
        "ranlib.realpath", "ranlib.sha256",
        "c_launcher.command", "c_launcher.realpath", "c_launcher.sha256",
        "cxx_launcher.command", "cxx_launcher.realpath", "cxx_launcher.sha256",
        "cuda_launcher.command", "cuda_launcher.realpath", "cuda_launcher.sha256",
        "cmake.realpath", "cmake.version", "cmake.sha256",
        "toolchain.realpath", "toolchain.sha256",
        "sysroot.general", "sysroot.compile", "sysroot.link",
    )),
    (8, "architecture", (
        "system", "processor", "generator", "build_type", "c.flags",
        "cxx.flags", "cuda.flags", "shared_linker.flags", "cxx.standard",
        "cxx.extensions", "hidden_visibility", "cuda.architectures",
        "option.descriptor_validation_only", "option.build_probes",
        "option.build_tests", "strict_temporary_routing",
        "option.with_cugeo_proj", "cugeo_proj.version", "cugeo_proj.library.realpath",
        "cugeo_proj.library.soname", "cugeo_proj.library.sha256",
        "cugeo_proj.include.file_count", "cugeo_proj.include.tree_sha256",
        "geography_crs.enabled", "geography_crs.library_sha256", "geography_crs.api_sha256",
    )),
    (9, "patch-manifest", ("candidate_manifest.sha256", "patch.count")),
    (10, "source-closure", (
        "api.sha256", "arrow.sha256", "native_dependency_verifier.sha256",
        "source_inventory_verifier.sha256", "velox_validator.sha256", "spatial_capabilities.sha256",
        "nanoarrow_archive.sha256", "source.file_count", "source.tree_sha256",
    )),
)

SCHEMA_ENCODING = "encoding=ascii-lf;counts=canonical-decimal-u32;values=utf8-lowerhex\n"
COMPLETE_VECTOR_DIGESTS = (
    "adc4b322058977de6c2803045f6444a49f4427264823b85c8a50ef0f160bc322",
    "6b2adab89868f690dc203ad992b07f880188facb68a44ce2b451667c24fb18b2",
    "26ecaf8917a1a6f812e6c0e1c639cb54b88b73e751bc9ff29203aee8b2a8bf00",
    "78af44068fbd54e39d195479c86b0d5f0a5c29cb1a6e24f079ce1b72b94680fb",
    "88361a4c1a510761ae4be69763292e0edfe27ded89f508771c92cc27b86c486e",
    "22ea25d6b98a962d0d6593653d5a15250b7211b8cfed5bee84d93c44326263aa",
    "df51c8212fa72009807358ea476758903742f69a60921d3c5be514204f0e3e20",
    "43019601192bab9eb07786b40b4f900b44123d2aa451bc1c68984e94da1dea24",
    "98a6668cd1eefbae4903641c74526c8a783f093c3fa41e176591e22743eef5ba",
    "aba0436a1eb080ec03a047a93c1d6444c24bcf209950205d92b3445dcd5e20cf",
)


def component_schema(kind: int, name: str, keys: tuple[str, ...]) -> str:
    schema_keys = list(keys)
    if kind == 9:
        schema_keys.extend(("patch.<i>.order", "patch.<i>.id", "patch.<i>.sha256"))
    definition = ("spatial-cudf/build-component-schema\n" + SCHEMA_ENCODING
                  + f"kind={kind}\nname={name}\n"
                  + "".join(f"property={key}\n" for key in schema_keys))
    if kind == 10:
        definition += ("source.tree=backends/cudf,backends/cudf-interop,common/metadata,"
                       "backends/velox/tools/prepare-velox.py,tools/native/prebuilt_package_manifest.py,"
                       "backends/cuda/cmake/CudaArchitectures.cmake,"
                       "crates/plan/src/*.rs,crates/plan/examples/semantic_identities/*.rs,"
                       "crates/plan/examples/semantic_identities.rs,crates/plan/Cargo.toml,"
                       "Cargo.toml,Cargo.lock,rust-toolchain.toml\n")
    return hashlib.sha256(definition.encode("ascii")).hexdigest()


COMPONENT_SCHEMAS = {kind: component_schema(kind, name, keys)
                     for kind, name, keys in COMPONENTS if kind >= 7}
NATIVE_VERSIONS = {
    1: "26.08.0",
    2: "26.08.0",
    3: "3.4.3.0",
    4: "12.9.86",
    5: "12.9.86",
    6: "0.1.0",
}


def digest_text(label: str) -> str:
    return hashlib.sha256(label.encode("utf-8")).hexdigest()


def fixture_value(fixture: str, kind: int, key: str) -> str:
    descriptor = fixture == "descriptor"
    dependency = kind <= 6
    cuda_compiler = kind == 7 and key.startswith(("cuda.", "cuda_host."))

    # The descriptor fixture is built without cugeo-proj, the native one with it.
    if key.startswith("cugeo_proj.") and descriptor:
        return "0" if key.endswith(".file_count") else "unavailable"
    if key == "cugeo_proj.version":
        return "0.1.0"
    if key == "patch.count":
        return "0" if descriptor else "2"
    if key == "source.file_count":
        return "3"
    if key.endswith(".file_count"):
        return "0" if descriptor and dependency else "7"
    if key.endswith("sha256"):
        if descriptor and key.startswith("geography_crs."):
            return "unavailable"
        if descriptor and (dependency or cuda_compiler or "launcher" in key or key.startswith("toolchain.")):
            return "unavailable"
        return digest_text(f"{fixture}:{kind}:{key}")
    if key.endswith(".realpath") or key == "root.realpath":
        if descriptor and (dependency or cuda_compiler or "launcher" in key or key.startswith("toolchain.")):
            return "unavailable"
        return f"/fixture/{fixture}/{kind}/{key.replace('.', '/')}"
    if key.endswith(".soname"):
        return "unavailable" if descriptor and dependency else f"libfixture-{kind}.so.1"
    if key.endswith(".command"):
        return "unavailable" if descriptor else f"fixture-launcher-{key.split('_')[0]}"
    if key.endswith(".id"):
        if descriptor and cuda_compiler:
            return "unavailable"
        return "NVIDIA" if key == "cuda.id" else "GNU"
    if key.endswith(".version"):
        if descriptor and cuda_compiler:
            return "unavailable"
        return "12.9.86" if key == "cuda.version" else "14.4.0"
    if key.startswith("sysroot."):
        return ""

    values = {
        "system": "Linux",
        "processor": "x86_64",
        "generator": "Ninja",
        "build_type": "Release",
        "c.flags": "-O3 -DNDEBUG",
        "cxx.flags": "-O3 -DNDEBUG",
        "cuda.flags": "" if descriptor else "-O3 -DNDEBUG",
        "shared_linker.flags": "",
        "cxx.standard": "20",
        "cxx.extensions": "OFF",
        "hidden_visibility": "ON",
        "cuda.architectures": "89",
        "option.descriptor_validation_only": "ON" if descriptor else "OFF",
        "option.build_probes": "OFF",
        "option.build_tests": "ON",
        "strict_temporary_routing": "OFF" if descriptor else "ON",
        "option.with_cugeo_proj": "OFF" if descriptor else "ON",
        "geography_crs.enabled": "0" if descriptor else "1",
    }
    return values.get(key, f"fixture-{fixture}-{kind}-{key}")


def properties(fixture: str, kind: int, base_keys: tuple[str, ...]) -> list[tuple[str, str]]:
    keys = list(base_keys)
    if kind == 9 and fixture == "native":
        for index in range(2):
            keys.extend((f"patch.{index}.order", f"patch.{index}.id", f"patch.{index}.sha256"))
    values: list[tuple[str, str]] = []
    for key in keys:
        if key.startswith("patch.") and key.endswith(".order"):
            value = str(int(key.split(".")[1]) + 1)
        elif key.startswith("patch.") and key.endswith(".id"):
            value = f"fixture_patch_{key.split('.')[1]}"
        else:
            value = fixture_value(fixture, kind, key)
        values.append((key, value))
    return values


def component_stream(kind: int, name: str, version: str, props: list[tuple[str, str]]) -> bytes:
    chunks = [
        b"spatial-cudf/build-component\n",
        f"kind={kind}\n".encode("ascii"),
        f"name={name}\n".encode("ascii"),
        f"version={version.encode('utf-8').hex()}\n".encode("ascii"),
        f"property-count={len(props)}\n".encode("ascii"),
    ]
    chunks.extend(f"{key}={value.encode('utf-8').hex()}\n".encode("ascii") for key, value in props)
    return b"".join(chunks)


def complete_stream(components: list[dict[str, object]]) -> bytes:
    chunks = [b"spatial-cudf/complete-backend\n", b"abi=2\n", b"component-count=10\n"]
    for component in components:
        chunks.append(
            (
                f"component={component['kind']}:{component['name']}:"
                f"{str(component['version']).encode('utf-8').hex()}:"
                f"{component['digest_sha256']}\n"
            ).encode("ascii")
        )
    return b"".join(chunks)


def make_fixture(name: str) -> dict[str, object]:
    records: list[dict[str, object]] = []
    for kind, component_name, keys in COMPONENTS:
        version = "unavailable" if name == "descriptor" and kind <= 6 else NATIVE_VERSIONS.get(kind, COMPONENT_SCHEMAS.get(kind))
        props = properties(name, kind, keys)
        stream = component_stream(kind, component_name, version, props)
        records.append(
            {
                "kind": kind,
                "name": component_name,
                "version": version,
                "property_count": len(props),
                "properties": [{"key": key, "value": value} for key, value in props],
                "canonical_stream_hex": stream.hex(),
                "digest_sha256": hashlib.sha256(stream).hexdigest(),
            }
        )
    stream = complete_stream(records)
    return {
        "name": name,
        "components": records,
        "canonical_complete_stream_hex": stream.hex(),
        "complete_digest_sha256": hashlib.sha256(stream).hexdigest(),
    }


def validate_fixture(fixture: dict[str, object]) -> None:
    name = str(fixture["name"])
    if name not in {"descriptor", "native"}:
        raise ValueError(f"unknown fixture name: {name}")
    components = fixture["components"]
    if not isinstance(components, list) or len(components) != 10:
        raise ValueError("fixture must contain exactly ten components")
    for expected, component in zip(COMPONENTS, components, strict=True):
        kind, component_name, base_keys = expected
        if component["kind"] != kind or component["name"] != component_name:
            raise ValueError(f"component {kind} kind/name mismatch")
        if kind >= 7 and component["version"] != COMPONENT_SCHEMAS[kind]:
            raise ValueError(f"component {kind} schema identity mismatch")
        actual_properties = component["properties"]
        if not isinstance(actual_properties, list):
            raise ValueError(f"component {kind} properties are not an array")
        actual_keys = [str(item["key"]) for item in actual_properties]
        if kind == 9:
            if len(actual_properties) < 2 or actual_keys[:2] != list(base_keys):
                raise ValueError("patch component prefix mismatch")
            patch_count_text = str(actual_properties[1]["value"])
            if not re.fullmatch(r"0|[1-9][0-9]*", patch_count_text):
                raise ValueError("patch count is not canonical decimal")
            patch_count = int(patch_count_text)
            fixture_patch_count = 0 if name == "descriptor" else 2
            if patch_count != fixture_patch_count:
                raise ValueError("fixture patch count mismatch")
            expected_keys = list(base_keys)
            for index in range(patch_count):
                expected_keys.extend(
                    (f"patch.{index}.order", f"patch.{index}.id", f"patch.{index}.sha256")
                )
            if len(actual_properties) != 2 + 3 * patch_count or actual_keys != expected_keys:
                raise ValueError("patch property shape/order mismatch")
            for index in range(patch_count):
                order = str(actual_properties[2 + 3 * index]["value"])
                if order != str(index + 1):
                    raise ValueError(f"patch {index} order mismatch")
        else:
            expected_keys = list(base_keys)
            if actual_keys != expected_keys:
                raise ValueError(f"component {kind} property keys mismatch")
        if component["property_count"] != len(expected_keys):
            raise ValueError(f"component {kind} property count mismatch")
        for item in actual_properties:
            key = str(item["key"])
            value = str(item["value"])
            if key.endswith("sha256"):
                if value != "unavailable" and not re.fullmatch(r"[0-9a-f]{64}", value):
                    raise ValueError(f"invalid SHA-256 value for {key}")
            if key.endswith(".realpath") or key == "root.realpath":
                if value != "unavailable" and not (value.startswith("/") and not value.endswith("/")):
                    raise ValueError(f"invalid real path for {key}")
            if key.endswith(".file_count") or key == "patch.count" or key.endswith(".order"):
                if not re.fullmatch(r"0|[1-9][0-9]*", value):
                    raise ValueError(f"invalid canonical count for {key}")
            if key in {
                "cxx.extensions",
                "hidden_visibility",
                "option.descriptor_validation_only",
                "option.build_probes",
                "option.build_tests",
                "strict_temporary_routing",
                "option.with_cugeo_proj",
            }:
                if value not in {"ON", "OFF"}:
                    raise ValueError(f"invalid Boolean value for {key}")
        stream = bytes.fromhex(str(component["canonical_stream_hex"]))
        expected_stream = component_stream(
            kind,
            component_name,
            str(component["version"]),
            [(str(item["key"]), str(item["value"])) for item in actual_properties],
        )
        if stream != expected_stream:
            raise ValueError(f"component {kind} canonical stream mismatch")
        if hashlib.sha256(stream).hexdigest() != component["digest_sha256"]:
            raise ValueError(f"component {kind} digest mismatch")
    stream = bytes.fromhex(str(fixture["canonical_complete_stream_hex"]))
    if stream != complete_stream(components):
        raise ValueError("complete canonical stream mismatch")
    if hashlib.sha256(stream).hexdigest() != fixture["complete_digest_sha256"]:
        raise ValueError("complete digest mismatch")


def refresh_hashes(fixture: dict[str, object], component_index: int) -> None:
    component = fixture["components"][component_index]
    props = [(str(item["key"]), str(item["value"])) for item in component["properties"]]
    stream = component_stream(
        int(component["kind"]), str(component["name"]), str(component["version"]), props
    )
    component["canonical_stream_hex"] = stream.hex()
    component["digest_sha256"] = hashlib.sha256(stream).hexdigest()
    complete = complete_stream(fixture["components"])
    fixture["canonical_complete_stream_hex"] = complete.hex()
    fixture["complete_digest_sha256"] = hashlib.sha256(complete).hexdigest()


def validate_rejection_self_tests(document: dict[str, object]) -> None:
    native = document["fixtures"][1]
    for property_index, hostile_value in ((1, "7"), (2, "99")):
        hostile = deepcopy(native)
        hostile["components"][8]["properties"][property_index]["value"] = hostile_value
        refresh_hashes(hostile, 8)
        try:
            validate_fixture(hostile)
        except ValueError:  # fail-open-ok: rejection is the expected outcome; the raise after the try fails an accepted mutation
            continue
        raise RuntimeError(f"validator accepted hostile patch mutation at {property_index}")


def main() -> None:
    document = {
        "kind": "spatial-cudf-build-identity-format-vectors",
        "schema": hashlib.sha256(b"spatial-cudf/build-identity-format-vectors\nfixtures=descriptor,native\ncomponents=ordered-kind,name,version,property_count,properties,canonical_stream_hex,digest_sha256\ncomplete=canonical_complete_stream_hex,complete_digest_sha256\n").hexdigest(),
        "fixtures": [make_fixture("descriptor"), make_fixture("native")],
    }
    for fixture in document["fixtures"]:
        validate_fixture(fixture)
    validate_rejection_self_tests(document)
    output = Path(__file__).resolve().parents[1] / "backends/cudf/tests/identity-fixtures.json"
    output.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    pins = {"file_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "complete": {fixture["name"]: fixture["complete_digest_sha256"]
                         for fixture in document["fixtures"]}}
    output.with_name("identity-fixture-pins.json").write_text(json.dumps(pins, indent=2) + "\n")
    vector = [{"kind": kind, "name": name, "version": "unavailable" if kind < 7 else COMPONENT_SCHEMAS[kind],
               "digest_sha256": digest}
              for (kind, name, _), digest in zip(COMPONENTS, COMPLETE_VECTOR_DIGESTS, strict=True)]
    vector_digest = hashlib.sha256(complete_stream(vector)).hexdigest()
    output.with_name("identity-fixture-pins.hpp").write_text(
        SPDX_HEADER
        + "\n// Generated by tools/generate_cugeo_geometry_cudf_identity_fixtures.py.\n"
        "#pragma once\n#include <array>\n#include <string_view>\nnamespace identity_fixture {\n"
        "inline constexpr std::array<std::string_view, 10> complete_vector_digests{\n"
        + ",\n".join(f'  "{digest}"' for digest in COMPLETE_VECTOR_DIGESTS)
        + "};\ninline constexpr std::string_view complete_vector_digest = "
        + f'"{vector_digest}";\n}}\n')
    mirror = output.parents[3] / "crates/execution/src/data/c_abi/build_component_schemas.rs"
    mirror.parent.mkdir(parents=True, exist_ok=True)
    mirror.write_text(
        SPDX_HEADER
        + "\n// Generated by tools/generate_cugeo_geometry_cudf_identity_fixtures.py.\n"
        "pub const BUILD_COMPONENT_SCHEMA_IDENTITIES: [&[u8]; 4] = [\n"
        + "".join(f'    b"{COMPONENT_SCHEMAS[kind]}",\n' for kind in range(7, 11))
        + "];\n", encoding="utf-8",
    )
    for fixture in document["fixtures"]:
        print(f"{fixture['name']} {fixture['complete_digest_sha256']}")


if __name__ == "__main__":
    main()
