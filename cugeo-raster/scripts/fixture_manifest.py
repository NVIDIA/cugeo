#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Load, validate, and verify cugeo-raster fixture/oracle manifests offline."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

try:
    from scripts.jpeg2000_evidence_identity import (
        CANONICAL_GENERATOR_SHA256,
    )
except ModuleNotFoundError:
    from jpeg2000_evidence_identity import (  # type: ignore[no-redef]
        CANONICAL_GENERATOR_SHA256,
    )


MANIFEST_TYPE = "curaster-fixture-oracle-manifest"
SCHEMA_VERSION = 1
SCHEMA_ID = "https://curaster.local/schemas/fixture-oracle-manifest-v1.json"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
RECIPE_KINDS = {"generation", "mutation", "download", "identity"}
PROVENANCE_KINDS = {"first-party", "third-party", "derived-third-party"}
REDISTRIBUTION = {"allowed", "allowed-with-notice", "restricted", "unknown"}
SUPPORT_CLASSIFICATIONS = {"required", "qualified-candidate", "explicit-rejection"}
OUTCOMES = {"success", "failure"}
FAILURE_PHASES = {"open", "parse", "plan", "enqueue", "execute", "finalize"}
MUTATION_EXPECTATIONS = {
    "expected-output",
    "must-remain-unchanged",
    "permitted-after-enqueue",
}
VERSION_PLACEHOLDERS = {"unknown", "unspecified", "latest", "none", "tbd", "n/a"}


class ManifestError(ValueError):
    """A manifest is malformed or its offline evidence cannot be verified."""


def _fail(location: str, message: str) -> None:
    raise ManifestError(f"{location}: {message}")


def _object(value: Any, location: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        _fail(location, "must be an object")
    return value


def _array(value: Any, location: str) -> Sequence[Any]:
    if not isinstance(value, list):
        _fail(location, "must be an array")
    return value


def _keys(
    value: Mapping[str, Any],
    location: str,
    required: set[str],
    optional: set[str] | None = None,
) -> None:
    optional = optional or set()
    missing = required - value.keys()
    if missing:
        _fail(location, f"missing required field(s): {', '.join(sorted(missing))}")
    extra = value.keys() - required - optional
    if extra:
        _fail(location, f"unknown field(s): {', '.join(sorted(extra))}")


def _string(value: Any, location: str) -> str:
    if not isinstance(value, str) or not value.strip():
        _fail(location, "must be a non-empty string")
    return value


def _integer(value: Any, location: str, *, minimum: int | None = None) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        _fail(location, "must be an integer")
    if minimum is not None and value < minimum:
        _fail(location, f"must be at least {minimum}")
    return value


def _sha256(value: Any, location: str) -> str:
    digest = _string(value, location)
    if not SHA256_RE.fullmatch(digest):
        _fail(location, "must be a lowercase 64-hex SHA-256")
    return digest


def _version(value: Any, location: str) -> str:
    version = _string(value, location)
    if version.strip().casefold() in VERSION_PLACEHOLDERS:
        _fail(location, "must identify an exact recorded version")
    return version


def _enum(value: Any, location: str, allowed: set[str]) -> str:
    result = _string(value, location)
    if result not in allowed:
        _fail(location, f"must be one of {', '.join(sorted(allowed))}")
    return result


def _path(value: Any, location: str) -> str:
    result = _string(value, location)
    if pathlib.PurePath(result).is_absolute():
        _fail(location, "must be relative to the manifest")
    return result


def _file_record(value: Any, location: str) -> Mapping[str, Any]:
    record = _object(value, location)
    _keys(record, location, {"path", "sha256"}, {"media_type"})
    _path(record["path"], f"{location}.path")
    _sha256(record["sha256"], f"{location}.sha256")
    if "media_type" in record:
        _string(record["media_type"], f"{location}.media_type")
    return record


def _validate_source(value: Any, location: str) -> None:
    source = _object(value, location)
    _keys(source, location, {"id", "file", "provenance", "license"})
    _string(source["id"], f"{location}.id")
    _file_record(source["file"], f"{location}.file")

    provenance = _object(source["provenance"], f"{location}.provenance")
    _keys(
        provenance,
        f"{location}.provenance",
        {"kind", "origin", "revision", "retrieved_on", "description"},
    )
    _enum(
        provenance["kind"],
        f"{location}.provenance.kind",
        PROVENANCE_KINDS,
    )
    for name in ("origin", "revision", "retrieved_on", "description"):
        _string(provenance[name], f"{location}.provenance.{name}")

    license_record = _object(source["license"], f"{location}.license")
    _keys(
        license_record,
        f"{location}.license",
        {"name", "url", "record", "redistribution", "required_notice"},
    )
    for name in ("name", "url"):
        _string(license_record[name], f"{location}.license.{name}")
    _file_record(license_record["record"], f"{location}.license.record")
    redistribution = _enum(
        license_record["redistribution"],
        f"{location}.license.redistribution",
        REDISTRIBUTION,
    )
    if license_record["required_notice"] is not None:
        _string(
            license_record["required_notice"],
            f"{location}.license.required_notice",
        )
    elif redistribution == "allowed-with-notice":
        _fail(
            f"{location}.license.required_notice",
            "must be a non-empty string when redistribution is allowed-with-notice",
        )


def _validate_recipe(value: Any, location: str) -> None:
    recipe = _object(value, location)
    _keys(
        recipe,
        location,
        {"kind", "id", "version", "seed", "tool", "command", "options", "inputs"},
    )
    _enum(recipe["kind"], f"{location}.kind", RECIPE_KINDS)
    _string(recipe["id"], f"{location}.id")
    _version(recipe["version"], f"{location}.version")
    _integer(recipe["seed"], f"{location}.seed", minimum=0)

    tool = _object(recipe["tool"], f"{location}.tool")
    _keys(tool, f"{location}.tool", {"name", "version"})
    _string(tool["name"], f"{location}.tool.name")
    _version(tool["version"], f"{location}.tool.version")

    command = _array(recipe["command"], f"{location}.command")
    if not command:
        _fail(f"{location}.command", "must not be empty")
    for index, argument in enumerate(command):
        _string(argument, f"{location}.command[{index}]")
    _object(recipe["options"], f"{location}.options")
    inputs = _array(recipe["inputs"], f"{location}.inputs")
    if not inputs:
        _fail(f"{location}.inputs", "must not be empty")
    for index, record in enumerate(inputs):
        _file_record(record, f"{location}.inputs[{index}]")


def _validate_structure(value: Any, location: str) -> None:
    structure = _object(value, location)
    required = {
        "format_family",
        "container",
        "width",
        "height",
        "components",
        "dtype",
        "sample_bits",
        "byte_order",
        "interleave",
        "organization",
        "block",
        "compression",
        "predictor",
        "levels",
        "source_window",
        "metadata",
    }
    _keys(structure, location, required)
    for name in (
        "format_family",
        "container",
        "dtype",
        "byte_order",
        "interleave",
        "organization",
        "compression",
        "predictor",
    ):
        _string(structure[name], f"{location}.{name}")
    for name in ("width", "height", "components", "sample_bits", "levels"):
        _integer(structure[name], f"{location}.{name}", minimum=1)
    block = structure["block"]
    if block is not None:
        block = _object(block, f"{location}.block")
        _keys(block, f"{location}.block", {"kind", "width", "height"})
        _string(block["kind"], f"{location}.block.kind")
        _integer(block["width"], f"{location}.block.width", minimum=1)
        _integer(block["height"], f"{location}.block.height", minimum=1)
    window = structure["source_window"]
    if window is not None:
        window = _array(window, f"{location}.source_window")
        if len(window) != 4:
            _fail(f"{location}.source_window", "must contain x, y, width, height")
        for index, number in enumerate(window):
            _integer(number, f"{location}.source_window[{index}]", minimum=0)
        if window[2] < 1 or window[3] < 1:
            _fail(f"{location}.source_window", "width and height must be positive")
    _object(structure["metadata"], f"{location}.metadata")


def _validate_oracle(value: Any, location: str) -> None:
    oracle = _object(value, location)
    _keys(
        oracle,
        location,
        {"producer", "driver", "options", "pixels", "status", "expected_error"},
    )
    producer = _object(oracle["producer"], f"{location}.producer")
    _keys(producer, f"{location}.producer", {"name", "version"})
    _string(producer["name"], f"{location}.producer.name")
    _version(producer["version"], f"{location}.producer.version")

    driver = _object(oracle["driver"], f"{location}.driver")
    _keys(driver, f"{location}.driver", {"required", "observed"})
    required = _string(driver["required"], f"{location}.driver.required")
    observed = _string(driver["observed"], f"{location}.driver.observed")
    if observed != required:
        _fail(
            f"{location}.driver.observed",
            f"driver substitution detected: required {required!r}, observed {observed!r}",
        )
    _object(oracle["options"], f"{location}.options")
    for name in ("pixels", "status"):
        if oracle[name] is not None:
            _file_record(oracle[name], f"{location}.{name}")
    expected_error = oracle["expected_error"]
    if expected_error is not None:
        expected_error = _object(expected_error, f"{location}.expected_error")
        _keys(
            expected_error,
            f"{location}.expected_error",
            {"category", "code", "message_contains"},
        )
        _string(expected_error["category"], f"{location}.expected_error.category")
        if expected_error["code"] is not None:
            _string(expected_error["code"], f"{location}.expected_error.code")
        _string(
            expected_error["message_contains"],
            f"{location}.expected_error.message_contains",
        )


def _validate_expectation(value: Any, location: str) -> None:
    expectation = _object(value, location)
    _keys(
        expectation,
        location,
        {"support_classification", "outcome", "failure_phase", "destination_mutation"},
    )
    support_classification = _enum(
        expectation["support_classification"],
        f"{location}.support_classification",
        SUPPORT_CLASSIFICATIONS,
    )
    outcome = _enum(expectation["outcome"], f"{location}.outcome", OUTCOMES)
    mutation = _enum(
        expectation["destination_mutation"],
        f"{location}.destination_mutation",
        MUTATION_EXPECTATIONS,
    )
    failure_phase = expectation["failure_phase"]
    if outcome == "success":
        if support_classification == "explicit-rejection":
            _fail(
                f"{location}.support_classification",
                "explicit-rejection requires a failure outcome",
            )
        if failure_phase is not None:
            _fail(f"{location}.failure_phase", "must be null for a successful fixture")
        if mutation != "expected-output":
            _fail(
                f"{location}.destination_mutation",
                "must be expected-output for a successful fixture",
            )
    else:
        _enum(failure_phase, f"{location}.failure_phase", FAILURE_PHASES)
        if mutation == "expected-output":
            _fail(
                f"{location}.destination_mutation",
                "must describe rejection behavior for a failing fixture",
            )
        if (
            failure_phase in {"open", "parse", "plan"}
            and mutation != "must-remain-unchanged"
        ):
            _fail(
                f"{location}.destination_mutation",
                f"{failure_phase} failures must leave the destination unchanged",
            )
        if mutation == "permitted-after-enqueue" and failure_phase not in {
            "enqueue",
            "execute",
            "finalize",
        }:
            _fail(
                f"{location}.destination_mutation",
                "permitted-after-enqueue requires an enqueue, execute, or finalize failure",
            )


def manifest_file_records(
    manifest: Mapping[str, Any],
) -> Iterator[tuple[str, str, Mapping[str, Any]]]:
    """Yield every local evidence file record from a validated manifest."""

    for fixture in manifest["fixtures"]:
        identifier = fixture["id"]
        yield identifier, "artifact", fixture["artifact"]
        yield identifier, "source", fixture["source"]["file"]
        yield identifier, "license", fixture["source"]["license"]["record"]
        for index, record in enumerate(fixture["recipe"]["inputs"]):
            yield identifier, f"recipe input {index}", record
        for name in ("pixels", "status"):
            record = fixture["oracle"][name]
            if record is not None:
                yield identifier, f"oracle {name}", record


def validate_manifest(manifest: Any) -> Mapping[str, Any]:
    """Validate one decoded v1 manifest and return it unchanged."""

    document = _object(manifest, "manifest")
    _keys(
        document,
        "manifest",
        {"$schema", "manifest_type", "schema_version", "fixtures"},
    )
    if document["$schema"] != SCHEMA_ID:
        _fail("manifest.$schema", f"must equal {SCHEMA_ID!r}")
    if document["manifest_type"] != MANIFEST_TYPE:
        _fail("manifest.manifest_type", f"must equal {MANIFEST_TYPE!r}")
    _integer(document["schema_version"], "manifest.schema_version", minimum=1)
    if document["schema_version"] != SCHEMA_VERSION:
        _fail("manifest.schema_version", f"only version {SCHEMA_VERSION} is supported")
    fixtures = _array(document["fixtures"], "manifest.fixtures")
    if not fixtures:
        _fail("manifest.fixtures", "must not be empty")
    identifiers: set[str] = set()
    for index, raw_fixture in enumerate(fixtures):
        location = f"manifest.fixtures[{index}]"
        fixture = _object(raw_fixture, location)
        _keys(
            fixture,
            location,
            {
                "id",
                "artifact",
                "source",
                "recipe",
                "structure",
                "oracle",
                "expectation",
            },
        )
        identifier = _string(fixture["id"], f"{location}.id")
        if identifier in identifiers:
            _fail(f"{location}.id", f"duplicate fixture id {identifier!r}")
        identifiers.add(identifier)
        _file_record(fixture["artifact"], f"{location}.artifact")
        _validate_source(fixture["source"], f"{location}.source")
        _validate_recipe(fixture["recipe"], f"{location}.recipe")
        _validate_structure(fixture["structure"], f"{location}.structure")
        _validate_oracle(fixture["oracle"], f"{location}.oracle")
        _validate_expectation(fixture["expectation"], f"{location}.expectation")
        if fixture["expectation"]["outcome"] == "success":
            if fixture["oracle"]["pixels"] is None:
                _fail(
                    f"{location}.oracle.pixels",
                    "successful fixtures require a pixel oracle hash",
                )
            if fixture["oracle"]["expected_error"] is not None:
                _fail(
                    f"{location}.oracle.expected_error",
                    "successful fixtures cannot declare an expected error",
                )
        elif all(
            fixture["oracle"][name] is None
            for name in ("pixels", "status", "expected_error")
        ):
            _fail(
                f"{location}.oracle",
                "failure fixtures require pixel/status evidence or a structured expected error",
            )
    return document


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ManifestError(f"manifest: duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_manifest(path: pathlib.Path | str) -> Mapping[str, Any]:
    """Read and structurally validate one JSON manifest."""

    manifest_path = pathlib.Path(path)
    try:
        with manifest_path.open("r", encoding="utf-8") as source:
            document = json.load(source, object_pairs_hook=_reject_duplicate_keys)
    except (OSError, json.JSONDecodeError) as error:
        raise ManifestError(
            f"{manifest_path}: cannot load manifest: {error}"
        ) from error
    return validate_manifest(document)


def _resolve_local_path(
    manifest_path: pathlib.Path,
    repository_root: pathlib.Path,
    relative_path: str,
) -> pathlib.Path:
    candidate = (manifest_path.parent / relative_path).resolve()
    try:
        candidate.relative_to(repository_root)
    except ValueError as error:
        raise ManifestError(
            f"{relative_path}: path escapes verification root {repository_root}"
        ) from error
    return candidate


def _digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    try:
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                value.update(chunk)
    except OSError as error:
        raise ManifestError(f"{path}: cannot read evidence file: {error}") from error
    return value.hexdigest()


def verify_manifest(
    manifest_path: pathlib.Path | str,
    *,
    repository_root: pathlib.Path | str,
) -> Mapping[str, Any]:
    """Validate a manifest and verify all referenced local bytes offline."""

    path = pathlib.Path(manifest_path).resolve()
    root = pathlib.Path(repository_root).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ManifestError(
            f"manifest {path} is outside verification root {root}"
        ) from error
    manifest = load_manifest(path)
    if path == root / "tests/data/sentinel2_safe/SOURCE_MANIFEST.json":
        evidence = json.loads((path.parent / "L1B_SCHEMA_VALIDATION.json").read_text())
        for document in [evidence, *evidence["variants"]]:
            source = _resolve_local_path(path, root, document["xml"])
            expected = document["xml_sha256"]
            if _digest(source) != expected:
                raise ManifestError("L1B schema validation does not describe the exact generated bytes")
        if evidence["validator"] != "xmlschema 3.4.3" or evidence["allow"] != "local" or [
            check["psd"] for check in evidence["checks"] if check["valid"] and check["schemas"]
        ] != ["15.2", "15.1"]:
            raise ManifestError("L1B schema validation requires both complete pinned PSD15 closures")
        if __package__:
            from scripts.validate_sentinel2_safe_schema import verify_evidence
        else:
            from validate_sentinel2_safe_schema import verify_evidence

        try:
            verify_evidence(path.parent)
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ManifestError(f"SAFE schema validation evidence: {error}") from error
    for identifier, label, record in manifest_file_records(manifest):
        evidence_path = _resolve_local_path(path, root, record["path"])
        if (
            path == root / "tests/data/jpeg2000/SOURCE_MANIFEST.json"
            and evidence_path == root / "scripts/generate_jpeg2000_qualification.py"
        ):
            if not evidence_path.is_file() or evidence_path.is_symlink():
                raise ManifestError(
                    f"fixture {identifier} {label}: current generator is not a regular file"
                )
            if record["sha256"] != CANONICAL_GENERATOR_SHA256:
                raise ManifestError(
                    f"fixture {identifier} {label}: captured generator identity drift"
                )
            continue
        actual = _digest(evidence_path)
        if actual != record["sha256"]:
            raise ManifestError(
                f"fixture {identifier} {label}: SHA-256 mismatch for "
                f"{record['path']}: expected {record['sha256']}, got {actual}"
            )
    if path == root / "tests/data/rpc_reproject_manifest.json" or any(
        fixture["recipe"]["id"] == "rpc-warp-reference" for fixture in manifest["fixtures"]
    ):
        if __package__:
            from scripts.generate_rpc_reproject import manifest as rpc_manifest
        else:
            from generate_rpc_reproject import manifest as rpc_manifest
        try:
            artifact = _resolve_local_path(path, root, manifest["fixtures"][0]["artifact"]["path"])
            if manifest != rpc_manifest(artifact):
                raise ManifestError("RPC warp manifest differs from complete generated inputs")
        except (KeyError, TypeError, ValueError, RuntimeError, OSError) as error:
            raise ManifestError(f"RPC warp case evidence: {error}") from error
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifests", nargs="+", type=pathlib.Path)
    parser.add_argument(
        "--repository-root",
        type=pathlib.Path,
        default=pathlib.Path.cwd(),
        help="root that all manifest and evidence paths must remain under",
    )
    arguments = parser.parse_args(argv)
    total = 0
    try:
        for manifest_path in arguments.manifests:
            manifest = verify_manifest(
                manifest_path,
                repository_root=arguments.repository_root,
            )
            count = len(manifest["fixtures"])
            total += count
            print(f"verified {manifest_path}: {count} fixture(s)")
    except ManifestError as error:
        parser.exit(1, f"fixture manifest verification failed: {error}\n")
    print(f"offline fixture verification passed: {total} fixture(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
