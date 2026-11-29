#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independently verify and reproduce the checked-in identity vectors."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


COMPONENTS = (
    (1, "libcudf", ("library.realpath", "library.sha256", "cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (2, "rmm", ("library.realpath", "library.sha256", "cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (3, "cccl", ("cmake.file_count", "cmake.tree_sha256", "include.file_count", "include.tree_sha256")),
    (4, "cuda-runtime", ("cudart.realpath", "cudart.soname", "cudart.sha256", "cuda_driver_link.realpath", "cuda_driver_link.soname", "cuda_driver_link.sha256")),
    (5, "cuda-toolkit", ("root.realpath", "nvcc.realpath", "nvcc.sha256", "include.file_count", "include.tree_sha256")),
    (6, "cugeo-geometry-cuda", ("library.realpath", "library.soname", "library.sha256", "api.sha256", "include.file_count", "include.tree_sha256")),
    (7, "compiler-abi", (
        "c.realpath", "c.id", "c.version", "c.sha256", "cxx.realpath", "cxx.id",
        "cxx.version", "cxx.sha256", "cuda.realpath", "cuda.id", "cuda.version",
        "cuda.sha256", "cuda_host.realpath", "cuda_host.id", "cuda_host.version",
        "cuda_host.sha256", "linker.realpath", "linker.sha256", "ar.realpath",
        "ar.sha256", "ranlib.realpath", "ranlib.sha256", "c_launcher.command",
        "c_launcher.realpath", "c_launcher.sha256", "cxx_launcher.command",
        "cxx_launcher.realpath", "cxx_launcher.sha256", "cuda_launcher.command",
        "cuda_launcher.realpath", "cuda_launcher.sha256", "cmake.realpath",
        "cmake.version", "cmake.sha256", "toolchain.realpath", "toolchain.sha256",
        "sysroot.general", "sysroot.compile", "sysroot.link",
    )),
    (8, "architecture", (
        "system", "processor", "generator", "build_type", "c.flags", "cxx.flags",
        "cuda.flags", "shared_linker.flags", "cxx.standard", "cxx.extensions",
        "hidden_visibility", "cuda.architectures", "option.descriptor_validation_only",
        "option.build_probes", "option.build_tests", "strict_temporary_routing",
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


def fail(message: str) -> None:
    raise RuntimeError(message)


def decode_hex(value: object, subject: str) -> bytes:
    if not isinstance(value, str) or not re.fullmatch(r"(?:[0-9a-f]{2})*", value):
        fail(f"{subject}: noncanonical lowercase hex")
    return bytes.fromhex(value)


def component_bytes(component: dict[str, object]) -> bytes:
    properties = component["properties"]
    assert isinstance(properties, list)
    chunks = [
        b"spatial-cudf/build-component\n",
        f"kind={component['kind']}\n".encode("ascii"),
        f"name={component['name']}\n".encode("ascii"),
        f"version={str(component['version']).encode('utf-8').hex()}\n".encode("ascii"),
        f"property-count={len(properties)}\n".encode("ascii"),
    ]
    for item in properties:
        if not isinstance(item, dict) or set(item) != {"key", "value"}:
            fail("property object shape")
        key, value = item["key"], item["value"]
        if not isinstance(key, str) or not isinstance(value, str) or not key.isascii():
            fail("property text type")
        chunks.append(f"{key}={value.encode('utf-8').hex()}\n".encode("ascii"))
    return b"".join(chunks)


def complete_bytes(components: list[dict[str, object]]) -> bytes:
    chunks = [b"spatial-cudf/complete-backend\n", b"abi=2\n", b"component-count=10\n"]
    for component in components:
        chunks.append(
            f"component={component['kind']}:{component['name']}:"
            f"{str(component['version']).encode('utf-8').hex()}:"
            f"{component['digest_sha256']}\n".encode("ascii")
        )
    return b"".join(chunks)


def verify_document(raw: bytes, pins: dict) -> None:
    if hashlib.sha256(raw).hexdigest() != pins["file_sha256"]:
        fail("checked-in fixture byte digest changed without an explicit fixture review")
    document = json.loads(raw)
    if set(document) != {"kind", "schema", "fixtures"} or document["kind"] != "spatial-cudf-build-identity-format-vectors" or document["schema"] != "3f427fad6832f98883aedd5cb3ccb8e5e71d06101ac83250cc01e1075902cec4":
        fail("fixture document schema")
    fixtures = document["fixtures"]
    if not isinstance(fixtures, list) or [item.get("name") for item in fixtures] != ["descriptor", "native"]:
        fail("fixture set/order")
    for fixture in fixtures:
        name = fixture["name"]
        if set(fixture) != {"name", "components", "canonical_complete_stream_hex", "complete_digest_sha256"}:
            fail(f"{name}: fixture object shape")
        components = fixture["components"]
        if not isinstance(components, list) or len(components) != 10:
            fail(f"{name}: component count")
        for expected, component in zip(COMPONENTS, components, strict=True):
            kind, component_name, base_keys = expected
            if set(component) != {"kind", "name", "version", "property_count", "properties", "canonical_stream_hex", "digest_sha256"}:
                fail(f"{name}/{kind}: component object shape")
            if (component["kind"], component["name"]) != (kind, component_name):
                fail(f"{name}/{kind}: kind/name/order")
            properties = component["properties"]
            if not isinstance(properties, list):
                fail(f"{name}/{kind}: property array")
            keys = [item.get("key") for item in properties if isinstance(item, dict)]
            expected_keys = list(base_keys)
            if kind == 9:
                patch_count = 0 if name == "descriptor" else 2
                for index in range(patch_count):
                    expected_keys += [f"patch.{index}.order", f"patch.{index}.id", f"patch.{index}.sha256"]
                if len(properties) < 2 or properties[1].get("value") != str(patch_count):
                    fail(f"{name}: patch count")
                for index in range(patch_count):
                    if properties[2 + 3 * index].get("value") != str(index + 1):
                        fail(f"{name}: patch order {index}")
            if keys != expected_keys or component["property_count"] != len(expected_keys):
                fail(f"{name}/{kind}: property schema/order/count")
            if kind >= 7:
                schema_keys = list(base_keys)
                if kind == 9:
                    schema_keys += ["patch.<i>.order", "patch.<i>.id", "patch.<i>.sha256"]
                definition = ("spatial-cudf/build-component-schema\n"
                              "encoding=ascii-lf;counts=canonical-decimal-u32;values=utf8-lowerhex\n"
                              f"kind={kind}\nname={component_name}\n"
                              + "".join(f"property={key}\n" for key in schema_keys))
                if kind == 10:
                    definition += ("source.tree=backends/cudf,backends/cudf-interop,common/metadata,"
                                   "backends/velox/tools/prepare-velox.py,tools/native/prebuilt_package_manifest.py,"
                                   "backends/cuda/cmake/CudaArchitectures.cmake,"
                                   "crates/plan/src/*.rs,crates/plan/examples/semantic_identities/*.rs,"
                                   "crates/plan/examples/semantic_identities.rs,crates/plan/Cargo.toml,"
                                   "Cargo.toml,Cargo.lock,rust-toolchain.toml\n")
                if component["version"] != hashlib.sha256(definition.encode("ascii")).hexdigest():
                    fail(f"{name}/{kind}: schema identity")
            canonical = decode_hex(component["canonical_stream_hex"], f"{name}/{kind} stream")
            independently_built = component_bytes(component)
            if canonical != independently_built:
                fail(f"{name}/{kind}: canonical framing")
            digest = hashlib.sha256(canonical).hexdigest()
            if component["digest_sha256"] != digest:
                fail(f"{name}/{kind}: digest")
        complete = decode_hex(fixture["canonical_complete_stream_hex"], f"{name} complete stream")
        if complete != complete_bytes(components):
            fail(f"{name}: complete canonical framing")
        digest = hashlib.sha256(complete).hexdigest()
        if digest != fixture["complete_digest_sha256"] or digest != pins["complete"][name]:
            fail(f"{name}: complete digest")


def verify_regeneration(fixture: Path, generator: Path, work_dir: Path) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir) as temporary:
        root = Path(temporary) / "root"
        copied_generator = root / "tools" / generator.name
        generated = root / "backends" / "cudf" / "tests" / fixture.name
        copied_generator.parent.mkdir(parents=True)
        generated.parent.mkdir(parents=True)
        shutil.copyfile(generator, copied_generator)
        subprocess.run([sys.executable, str(copied_generator)], check=True, capture_output=True)
        if generated.read_bytes() != fixture.read_bytes():
            fail("fixture generator output is not byte-equal to the checked-in vectors")
        for name in ("identity-fixture-pins.json", "identity-fixture-pins.hpp"):
            if generated.with_name(name).read_bytes() != fixture.with_name(name).read_bytes():
                fail(f"{name} differs from canonical generation")
        relative = Path("crates/execution/src/data/c_abi/build_component_schemas.rs")
        if (root / relative).read_bytes() != (generator.parent.parent / relative).read_bytes():
            fail("component schema Rust mirror differs from canonical generation")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", required=True, type=Path)
    parser.add_argument("--generator", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    arguments = parser.parse_args()
    pins = json.loads(arguments.fixture.with_name("identity-fixture-pins.json").read_bytes())
    verify_document(arguments.fixture.read_bytes(), pins)
    verify_regeneration(arguments.fixture, arguments.generator, arguments.work_dir)


if __name__ == "__main__":
    main()
