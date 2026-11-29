#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Acquire and authenticate large external product-qualification inputs.

The tracked manifest is the authority.  Large third-party bytes remain under
``benchmarks/data/generated`` (or a caller-selected directory) and never become
an implicit test dependency.  Contract checking is entirely offline; download
and byte verification are explicit operations.

NOTICE AND DISCLAIMER: This software automatically retrieves, accesses or interacts with external materials. Those retrieved materials are not distributed with this software and are governed solely by separate terms, conditions and licenses. You are solely responsible for finding, reviewing and complying with all applicable terms, conditions, and licenses, and for verifying the security, integrity and suitability of any retrieved materials for your specific use case. This software is provided "AS IS", without warranty of any kind. The author makes no representations or warranties regarding any retrieved materials, and assumes no liability for any losses, damages, liabilities or legal consequences from your use or inability to use this software or any retrieved materials. Use this software and the retrieved materials at your own risk.
"""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import struct
import sys
import tempfile
from typing import Any, BinaryIO
import unicodedata
import urllib.error
import urllib.request
import zipfile
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "benchmarks/data/product-qualification-inputs-v1.json"
DEFAULT_OUTPUT = ROOT / "benchmarks/data/generated/product-qualification-inputs-v1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MD5_RE = re.compile(r"^[0-9a-f]{32}$")
PROGRESSIONS = {0: "LRCP", 1: "RLCP", 2: "RPCL", 3: "PCRL", 4: "CPRL"}
VERIFICATION_RECEIPT_SCHEMA = {
    "version": 1,
    "source_passes": 1,
    "temporary_snapshot_storage": "private-unlinked-tempfile",
    "temporary_snapshot_directory_policy": "TMPDIR-or-system-default",
    "archive_extracted": False,
}


class ContractError(ValueError):
    """The tracked acquisition contract or acquired bytes are invalid."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _safe_relative_path(value: object, label: str) -> Path:
    _require(isinstance(value, str) and value != "", f"{label} must be a path")
    _require("\\" not in value, f"{label} must use forward slashes")
    _require(
        all(part not in {"", "."} for part in value.split("/")),
        f"{label} must be normalized",
    )
    pure = PurePosixPath(value)
    _require(not pure.is_absolute(), f"{label} must be relative")
    _require(".." not in pure.parts, f"{label} must not traverse parents")
    return Path(*pure.parts)


def _portable_name_key(value: str, label: str) -> str:
    """Return a conservative cross-platform identity for an archive path."""
    name = _safe_relative_path(value, label).as_posix()
    reserved = {"con", "prn", "aux", "nul"} | {
        f"{prefix}{number}"
        for prefix in ("com", "lpt")
        for number in range(1, 10)
    }
    normalized: list[str] = []
    for component in name.split("/"):
        _require(
            not component.endswith((".", " ")),
            f"{label} has a platform-ambiguous component",
        )
        _require(
            ":" not in component and all(ord(character) >= 32 for character in component),
            f"{label} has a platform-ambiguous component",
        )
        key = unicodedata.normalize("NFC", component).casefold()
        _require(
            key.split(".", 1)[0] not in reserved,
            f"{label} has a reserved platform component",
        )
        normalized.append(key)
    return "/".join(normalized)


def _absolute_without_resolving(path: Path) -> Path:
    """Make a path absolute without following any symlink component."""
    return Path(os.path.abspath(os.fspath(path)))


def _existing_prefixes(path: Path) -> list[Path]:
    _require(path.is_absolute(), f"internal path is not absolute: {path}")
    prefixes = [Path(path.anchor)]
    for part in path.parts[1:]:
        prefixes.append(prefixes[-1] / part)
    return prefixes


def _reject_symlink_components(
    path: Path, label: str, *, leaf_must_be_directory: bool
) -> None:
    """Reject links and non-directory parents without resolving through them."""
    for component in _existing_prefixes(path):
        try:
            mode = component.lstat().st_mode
        except FileNotFoundError:
            continue
        except OSError as error:
            raise ContractError(
                f"cannot inspect {label} component {component}: {error}"
            ) from error
        _require(
            not stat.S_ISLNK(mode), f"{label} contains symlink component {component}"
        )
        if component != path or leaf_must_be_directory:
            _require(stat.S_ISDIR(mode), f"{label} component is not a directory: {component}")


def _checked_destination(output: Path, value: object, *, create_parents: bool) -> Path:
    relative = _safe_relative_path(value, "asset path")
    root = _absolute_without_resolving(output)
    _reject_symlink_components(root, "output root", leaf_must_be_directory=True)
    if create_parents:
        try:
            root.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ContractError(f"cannot create output root {root}: {error}") from error
        _reject_symlink_components(root, "output root", leaf_must_be_directory=True)

    destination = root / relative
    try:
        destination.relative_to(root)
    except ValueError as error:
        raise ContractError(f"asset destination escapes output root: {destination}") from error

    parent = destination.parent
    _reject_symlink_components(parent, "asset parent", leaf_must_be_directory=True)
    if create_parents:
        try:
            parent.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise ContractError(f"cannot create asset parent {parent}: {error}") from error
        _reject_symlink_components(parent, "asset parent", leaf_must_be_directory=True)
    _reject_symlink_components(destination, "asset destination", leaf_must_be_directory=False)
    return destination


def load_contract(path: Path = DEFAULT_MANIFEST) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"cannot read acquisition contract {path}: {error}") from error
    _require(isinstance(value, dict), "contract root must be an object")
    return value


def validate_contract(contract: dict[str, Any]) -> None:
    _require(
        contract.get("schema") == "cugeo.raster.product-qualification-inputs-v1",
        "unexpected acquisition contract schema",
    )
    _require(contract.get("schema_version") == 1, "unexpected schema version")
    _require(
        contract.get("verification_receipt_schema") == VERIFICATION_RECEIPT_SCHEMA,
        "unexpected verification receipt schema",
    )
    semantics = contract.get("qualification_eligibility_semantics")
    _require(
        isinstance(semantics, str) and "source input packet" in semantics,
        "qualification eligibility semantics are required",
    )
    datasets = contract.get("datasets")
    _require(isinstance(datasets, list) and datasets, "datasets must be nonempty")
    dataset_ids: set[str] = set()
    global_paths: set[Path] = set()
    for dataset in datasets:
        _require(isinstance(dataset, dict), "dataset records must be objects")
        identifier = dataset.get("id")
        _require(isinstance(identifier, str) and identifier, "dataset id is required")
        _require(identifier not in dataset_ids, f"duplicate dataset id {identifier}")
        dataset_ids.add(identifier)
        state = dataset.get("state")
        _require(
            state
            in {
                "ready-external",
                "acquisition-auth-required",
                "blocked-provenance",
            },
            f"{identifier}: invalid state",
        )
        eligible = dataset.get("qualification_eligible")
        _require(isinstance(eligible, bool), f"{identifier}: eligibility must be boolean")
        blockers = dataset.get("blockers")
        _require(isinstance(blockers, list), f"{identifier}: blockers must be a list")
        if eligible:
            _require(state == "ready-external", f"{identifier}: eligible state mismatch")
            _require(not blockers, f"{identifier}: eligible dataset cannot have blockers")
        else:
            _require(blockers, f"{identifier}: ineligible dataset must name blockers")
        licensing = dataset.get("licensing")
        _require(isinstance(licensing, dict), f"{identifier}: licensing is required")
        redistribution = licensing.get("redistribution")
        _require(
            redistribution in {"allowed-with-notice", "public-domain", "not-cleared"},
            f"{identifier}: invalid redistribution finding",
        )
        if redistribution == "not-cleared":
            _require(not eligible, f"{identifier}: uncleared input cannot be eligible")
            _require(state != "ready-external", f"{identifier}: uncleared input cannot be ready")
        if state == "ready-external":
            _require(eligible, f"{identifier}: ready state must be qualification eligible")
        if redistribution == "allowed-with-notice":
            notice = licensing.get("required_notice")
            _require(
                isinstance(notice, str) and notice.strip() != "",
                f"{identifier}: redistribution notice is required",
            )
        assets = dataset.get("assets")
        _require(isinstance(assets, list) and assets, f"{identifier}: assets are required")
        asset_ids: set[str] = set()
        for asset in assets:
            _require(isinstance(asset, dict), f"{identifier}: asset must be an object")
            asset_id = asset.get("id")
            _require(isinstance(asset_id, str) and asset_id, f"{identifier}: asset id missing")
            _require(asset_id not in asset_ids, f"{identifier}: duplicate asset {asset_id}")
            asset_ids.add(asset_id)
            path = _safe_relative_path(asset.get("path"), f"{identifier}/{asset_id} path")
            _require(path not in global_paths, f"duplicate output path {path}")
            global_paths.add(path)
            urls = asset.get("urls")
            local_only = asset.get("local_only", False)
            _require(
                isinstance(local_only, bool),
                f"{identifier}/{asset_id}: local_only must be boolean",
            )
            _require(isinstance(urls, list), f"{identifier}/{asset_id}: URLs must be a list")
            if local_only:
                _require(not urls, f"{identifier}/{asset_id}: local-only asset cannot claim URLs")
                _require(
                    isinstance(asset.get("expected_filename"), str)
                    and asset["expected_filename"] != "",
                    f"{identifier}/{asset_id}: local-only expected filename required",
                )
            else:
                _require(urls, f"{identifier}/{asset_id}: URLs missing")
            for url in urls:
                _require(
                    isinstance(url, str) and url.startswith("https://"),
                    f"{identifier}/{asset_id}: only explicit HTTPS URLs are allowed",
                )
            _require(
                isinstance(asset.get("bytes"), int) and asset["bytes"] > 0,
                f"{identifier}/{asset_id}: positive byte count required",
            )
            _require(
                isinstance(asset.get("sha256"), str)
                and SHA256_RE.fullmatch(asset["sha256"]) is not None,
                f"{identifier}/{asset_id}: lowercase SHA-256 required",
            )
            if "md5" in asset:
                _require(
                    isinstance(asset["md5"], str)
                    and MD5_RE.fullmatch(asset["md5"]) is not None,
                    f"{identifier}/{asset_id}: lowercase MD5 required",
                )
            materialized = asset.get("materialized_product")
            if "materialized_product" in asset:
                _require(
                    isinstance(materialized, dict),
                    f"{asset_id}: materialized product object required",
                )
                _require(
                    local_only, f"{asset_id}: materialized product must be local-only"
                )
                product_id = _safe_relative_path(
                    materialized.get("id"), f"{asset_id} product id"
                )
                _require(
                    len(product_id.parts) == 1,
                    f"{asset_id}: product id must be one component",
                )
                for field in ("expected_records", "expected_payload_bytes"):
                    _require(
                        isinstance(materialized.get(field), int)
                        and materialized[field] > 0,
                        f"{asset_id}: positive {field} required",
                    )
                required = materialized.get("required_members")
                _require(
                    isinstance(required, list) and required,
                    f"{asset_id}: required members must be nonempty",
                )
                keys = [
                    _portable_name_key(name, f"{asset_id} required member")
                    for name in required
                ]
                _require(
                    len(keys) == len(set(keys)),
                    f"{asset_id}: platform-colliding required members",
                )
                format_name = materialized.get("format", "corpus-json")
                _require(
                    format_name in ("corpus-json", "esa-safe"),
                    f"{asset_id}: unknown materialized format",
                )
                if format_name == "esa-safe":
                    esa_records = materialized.get("esa_records")
                    unlisted = materialized.get("unlisted_members")
                    _require(
                        isinstance(esa_records, int) and esa_records > 0 and isinstance(unlisted, list)
                        and 1 + esa_records + len(unlisted) == materialized["expected_records"],
                        f"{asset_id}: invalid extracted SAFE record counts",
                    )
                    for item in unlisted:
                        _require(isinstance(item, dict), f"{asset_id}: SAFE member object required")
                        _safe_relative_path(item.get("name"), f"{asset_id} SAFE member")
                        _require(
                            isinstance(item.get("bytes"), int) and item["bytes"] > 0,
                            f"{asset_id}: positive SAFE member size required",
                        )
                        _require(
                            isinstance(item.get("sha256"), str) and SHA256_RE.fullmatch(item["sha256"]) is not None,
                            f"{asset_id}: SAFE member SHA-256 required",
                        )
            archive_member_keys: set[str] = set()
            for member in asset.get("archive_members", []):
                _require(isinstance(member, dict), f"{identifier}/{asset_id}: member object")
                member_name = member.get("name")
                _safe_relative_path(member_name, f"{identifier}/{asset_id} member")
                member_key = _portable_name_key(
                    member_name, f"{identifier}/{asset_id} member"
                )
                _require(
                    member_key not in archive_member_keys,
                    f"{identifier}/{asset_id}: platform-colliding archive members",
                )
                archive_member_keys.add(member_key)
                _require(
                    isinstance(member.get("bytes"), int) and member["bytes"] > 0,
                    f"{identifier}/{asset_id}: member byte count required",
                )
                _require(
                    isinstance(member.get("sha256"), str)
                    and SHA256_RE.fullmatch(member["sha256"]) is not None,
                    f"{identifier}/{asset_id}: member SHA-256 required",
                )
            safe_manifest = asset.get("safe_manifest")
            if safe_manifest is not None:
                _require(
                    isinstance(safe_manifest, dict),
                    f"{identifier}/{asset_id}: SAFE manifest contract must be an object",
                )
                manifest_member = safe_manifest.get("member")
                _safe_relative_path(
                    manifest_member,
                    f"{identifier}/{asset_id} SAFE manifest member",
                )
                manifest_key = _portable_name_key(
                    manifest_member,
                    f"{identifier}/{asset_id} SAFE manifest member",
                )
                _require(
                    safe_manifest.get("checksum_algorithm") == "SHA3-256",
                    f"{identifier}/{asset_id}: SAFE checksum algorithm must be SHA3-256",
                )
                _require(
                    isinstance(safe_manifest.get("expected_zip_members"), int)
                    and safe_manifest["expected_zip_members"] > 0,
                    f"{identifier}/{asset_id}: SAFE ZIP member count required",
                )
                _require(
                    isinstance(safe_manifest.get("expected_zip_uncompressed_bytes"), int)
                    and safe_manifest["expected_zip_uncompressed_bytes"] > 0,
                    f"{identifier}/{asset_id}: SAFE ZIP byte count required",
                )
                _require(
                    safe_manifest.get("zip_compression") == "stored",
                    f"{identifier}/{asset_id}: SAFE ZIP compression must be stored",
                )
                _require(
                    isinstance(safe_manifest.get("expected_records"), int)
                    and safe_manifest["expected_records"] > 0,
                    f"{identifier}/{asset_id}: SAFE record count required",
                )
                _require(
                    isinstance(safe_manifest.get("verified_payload_bytes"), int)
                    and safe_manifest["verified_payload_bytes"] > 0,
                    f"{identifier}/{asset_id}: SAFE verified byte count required",
                )
                unlisted = safe_manifest.get("allowed_unlisted_members")
                _require(
                    isinstance(unlisted, list),
                    f"{identifier}/{asset_id}: SAFE unlisted-member allowlist required",
                )
                unlisted_keys: list[str] = []
                for name in unlisted:
                    _safe_relative_path(name, f"{identifier}/{asset_id} SAFE unlisted member")
                    unlisted_keys.append(
                        _portable_name_key(
                            name, f"{identifier}/{asset_id} SAFE unlisted member"
                        )
                    )
                _require(
                    len(unlisted_keys) == len(set(unlisted_keys)),
                    f"{identifier}/{asset_id}: platform-colliding SAFE unlisted members",
                )
                _require(
                    manifest_key not in unlisted_keys,
                    f"{identifier}/{asset_id}: SAFE manifest is also unlisted",
                )
        qualification = dataset.get("qualification")
        _require(isinstance(qualification, dict), f"{identifier}: qualification is required")
        for reference in qualification.get("asset_refs", []):
            _require(reference in asset_ids, f"{identifier}: unknown asset reference {reference}")
        if identifier.startswith("sentinel2.") and not any(
            "materialized_product" in asset for asset in assets
        ):
            native = qualification.get("native")
            reduced = qualification.get("reduced")
            _require(isinstance(native, dict), f"{identifier}: native profile missing")
            _require(isinstance(reduced, list) and reduced, f"{identifier}: reduced profiles missing")
            _require(native.get("asset") in asset_ids, f"{identifier}: native asset missing")
            discards = [entry.get("discard_levels") for entry in reduced if isinstance(entry, dict)]
            _require(discards == sorted(set(discards)), f"{identifier}: reduced levels not unique/sorted")
            _require(all(isinstance(level, int) and level > 0 for level in discards), f"{identifier}: invalid discard level")


def datasets_by_id(contract: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {dataset["id"]: dataset for dataset in contract["datasets"]}


@contextmanager
def _authenticated_snapshot(
    source: BinaryIO, asset: dict[str, Any], label: Path
):
    """Authenticate one bounded source read, then yield its private snapshot."""
    algorithms = ("sha256", "md5") if "md5" in asset else ("sha256",)
    digests = {algorithm: hashlib.new(algorithm) for algorithm in algorithms}
    expected_size = asset["bytes"]
    copied = 0
    with tempfile.TemporaryFile(mode="w+b", prefix="cugeo-raster-product-verify-") as snapshot:
        while copied < expected_size:
            chunk = source.read(min(1024 * 1024, expected_size - copied))
            _require(chunk != b"", f"{label}: source ended at {copied} bytes")
            _require(
                len(chunk) <= expected_size - copied,
                f"{label}: source read exceeded declared {expected_size} bytes",
            )
            written = snapshot.write(chunk)
            _require(written == len(chunk), f"{label}: incomplete snapshot write")
            for digest in digests.values():
                digest.update(chunk)
            copied += len(chunk)
        _require(
            source.read(1) == b"",
            f"{label}: source exceeds declared {expected_size} bytes",
        )
        snapshot.flush()
        status = os.fstat(snapshot.fileno())
        _require(stat.S_ISREG(status.st_mode), f"{label}: snapshot is not a regular file")
        _require(status.st_size == expected_size, f"{label}: snapshot size mismatch")
        observed = {
            algorithm: digest.hexdigest() for algorithm, digest in digests.items()
        }
        _require(observed["sha256"] == asset["sha256"], f"{label}: SHA-256 mismatch")
        if "md5" in asset:
            _require(observed["md5"] == asset["md5"], f"{label}: MD5 mismatch")
        snapshot.seek(0)
        yield snapshot, observed


def _local_name(value: str, label: str) -> str:
    return _safe_relative_path(value, label).as_posix()


def _safe_payload_records(
    manifest_bytes: bytes, manifest_name: str, path: Path, spec: dict[str, Any]
) -> list[tuple[str, int, str]]:
    _require(
        b"<!DOCTYPE" not in manifest_bytes and b"<!ENTITY" not in manifest_bytes,
        f"{path}:{manifest_name}: XML document types and entities are forbidden",
    )
    try:
        root = ET.fromstring(manifest_bytes)
    except ET.ParseError as error:
        raise ContractError(f"{path}:{manifest_name}: invalid XML: {error}") from error

    manifest_parent = PurePosixPath(manifest_name).parent
    records: list[tuple[str, int, str]] = []
    for data_object in (node for node in root.iter() if node.tag.endswith("dataObject")):
        byte_stream = next(
            (node for node in data_object.iter() if node.tag.endswith("byteStream")), None
        )
        location = next(
            (node for node in data_object.iter() if node.tag.endswith("fileLocation")), None
        )
        checksum = next(
            (node for node in data_object.iter() if node.tag.endswith("checksum")), None
        )
        if byte_stream is None or location is None or checksum is None:
            continue
        algorithm = checksum.get("checksumName")
        _require(
            algorithm == spec["checksum_algorithm"],
            f"{path}:{manifest_name}: unexpected checksum algorithm {algorithm}",
        )
        href = location.get("href", "")
        if href.startswith("./"):
            href = href[2:]
        relative = PurePosixPath(_local_name(href, f"{path} SAFE href"))
        member_name = (manifest_parent / relative).as_posix()
        try:
            size = int(byte_stream.get("size", ""))
        except ValueError as error:
            raise ContractError(f"{path}:{manifest_name}: invalid byteStream size") from error
        digest = (checksum.text or "").strip().lower()
        _require(
            SHA256_RE.fullmatch(digest) is not None,
            f"{path}:{manifest_name}: invalid SHA3-256 checksum",
        )
        records.append((member_name, size, digest))

    _require(
        len(records) == spec["expected_records"],
        f"{path}:{manifest_name}: SAFE record count mismatch",
    )
    record_names = [name for name, _, _ in records]
    _require(
        len(record_names) == len(set(record_names)),
        f"{path}:{manifest_name}: duplicate SAFE payload references",
    )
    return records


def _verify_safe_manifest(
    archive: zipfile.ZipFile, spec: dict[str, Any], path: Path
) -> dict[str, Any]:
    infos = archive.infolist()
    _require(
        not any(info.is_dir() for info in infos),
        f"{path}: unexpected ZIP directory entries",
    )
    _require(
        len(infos) == spec["expected_zip_members"],
        f"{path}: ZIP member count mismatch",
    )
    _require(
        sum(info.file_size for info in infos) == spec["expected_zip_uncompressed_bytes"],
        f"{path}: ZIP uncompressed byte count mismatch",
    )
    _require(
        all(info.compress_type == zipfile.ZIP_STORED for info in infos),
        f"{path}: unexpected ZIP compression method",
    )
    names = [info.filename for info in infos]
    _require(len(names) == len(set(names)), f"{path}: duplicate ZIP member names")
    portable_keys = [_portable_name_key(name, f"{path} ZIP member") for name in names]
    _require(
        len(portable_keys) == len(set(portable_keys)),
        f"{path}: platform-colliding ZIP member names",
    )

    manifest_name = _local_name(spec["member"], f"{path} SAFE manifest member")
    try:
        manifest_bytes = archive.read(manifest_name)
    except KeyError as error:
        raise ContractError(f"{path}: missing SAFE manifest {manifest_name}") from error
    records = _safe_payload_records(manifest_bytes, manifest_name, path, spec)
    record_names = [name for name, _, _ in records]
    verified_bytes = 0
    for name, expected_size, expected_digest in records:
        try:
            info = archive.getinfo(name)
        except KeyError as error:
            raise ContractError(f"{path}: missing SAFE payload {name}") from error
        _require(info.file_size == expected_size, f"{path}:{name}: SAFE size mismatch")
        digest = hashlib.sha3_256()
        with archive.open(info) as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        _require(
            digest.hexdigest() == expected_digest,
            f"{path}:{name}: SAFE SHA3-256 mismatch",
        )
        verified_bytes += info.file_size
    _require(
        verified_bytes == spec["verified_payload_bytes"],
        f"{path}:{manifest_name}: SAFE verified byte count mismatch",
    )

    allowed_unlisted = {
        _local_name(name, f"{path} SAFE unlisted member")
        for name in spec["allowed_unlisted_members"]
    }
    actual_unlisted = set(names) - set(record_names) - {manifest_name}
    _require(
        actual_unlisted == allowed_unlisted,
        f"{path}:{manifest_name}: unlisted SAFE member set mismatch",
    )
    unlisted_sha256: dict[str, str] = {}
    for name in sorted(allowed_unlisted):
        digest = hashlib.sha256()
        with archive.open(name) as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        unlisted_sha256[name] = digest.hexdigest()
    return {
        "records": len(records),
        "verified_payload_bytes": verified_bytes,
        "allowed_unlisted_sha256": unlisted_sha256,
    }


def _verify_archive_members(
    asset_stream: BinaryIO, path: Path, asset: dict[str, Any]
) -> dict[str, Any]:
    members = asset.get("archive_members", [])
    if not members and asset.get("safe_manifest") is None:
        return {}
    observed: dict[str, Any] = {}
    try:
        asset_stream.seek(0)
        with zipfile.ZipFile(asset_stream) as archive:
            for expected in members:
                name = expected["name"]
                try:
                    info = archive.getinfo(name)
                except KeyError as error:
                    raise ContractError(f"{path}: missing archive member {name}") from error
                _require(info.file_size == expected["bytes"], f"{path}:{name}: size mismatch")
                digest = hashlib.sha256()
                with archive.open(info) as member_stream:
                    while chunk := member_stream.read(1024 * 1024):
                        digest.update(chunk)
                _require(
                    digest.hexdigest() == expected["sha256"],
                    f"{path}:{name}: SHA-256 mismatch",
                )
                expected_jp2 = expected.get("jpeg2000")
                if expected_jp2 is not None:
                    with archive.open(info) as member_stream:
                        actual_jp2 = _inspect_jp2_stream(
                            member_stream, f"{path}:{name}"
                        )
                    _require(
                        actual_jp2 == expected_jp2,
                        f"{path}:{name}: JP2 structure mismatch: {actual_jp2}",
                    )
            safe_manifest = asset.get("safe_manifest")
            if safe_manifest is not None:
                observed["safe_manifest"] = _verify_safe_manifest(
                    archive, safe_manifest, path
                )
    except zipfile.BadZipFile as error:
        raise ContractError(f"{path}: invalid ZIP archive") from error
    finally:
        asset_stream.seek(0)
    return observed


def _read_box_header(stream: BinaryIO) -> tuple[int, bytes, int] | None:
    raw = stream.read(8)
    if raw == b"":
        return None
    _require(len(raw) == 8, "truncated JP2 box header")
    length, kind = struct.unpack(">I4s", raw)
    header = 8
    if length == 1:
        extended = stream.read(8)
        _require(len(extended) == 8, "truncated extended JP2 box header")
        length = struct.unpack(">Q", extended)[0]
        header = 16
    _require(length == 0 or length >= header, "invalid JP2 box length")
    return length, kind, header


def _inspect_jp2_stream(stream: BinaryIO, label: object) -> dict[str, Any]:
    """Read only JP2/SIZ/COD structural fields needed by the contract."""
    while True:
        box = _read_box_header(stream)
        _require(box is not None, f"{label}: missing jp2c box")
        length, kind, header = box
        if kind == b"jp2c":
            break
        _require(length != 0, f"{label}: open-ended non-codestream JP2 box")
        stream.seek(length - header, os.SEEK_CUR)
    _require(stream.read(2) == b"\xff\x4f", f"{label}: missing JPEG2000 SOC")
    siz: dict[str, Any] | None = None
    cod: dict[str, Any] | None = None
    while True:
        marker = stream.read(2)
        _require(len(marker) == 2, f"{label}: truncated JPEG2000 main header")
        if marker == b"\xff\x93":
            break
        _require(marker[0] == 0xFF, f"{label}: invalid JPEG2000 marker")
        length_raw = stream.read(2)
        _require(len(length_raw) == 2, f"{label}: truncated marker length")
        length = struct.unpack(">H", length_raw)[0]
        _require(length >= 2, f"{label}: invalid marker length")
        payload = stream.read(length - 2)
        _require(len(payload) == length - 2, f"{label}: truncated marker payload")
        if marker == b"\xff\x51":
            _require(len(payload) >= 36, f"{label}: short SIZ marker")
            values = struct.unpack(">HIIIIIIIIH", payload[:36])
            _, xsiz, ysiz, xosiz, yosiz, xtsiz, ytsiz, _, _, components = values
            _require(len(payload) >= 36 + components * 3, f"{label}: short SIZ components")
            precisions = [(payload[36 + index * 3] & 0x7F) + 1 for index in range(components)]
            signed = [bool(payload[36 + index * 3] & 0x80) for index in range(components)]
            siz = {
                "width": xsiz - xosiz,
                "height": ysiz - yosiz,
                "tile_width": xtsiz,
                "tile_height": ytsiz,
                "components": components,
                "precision": precisions,
                "signed": signed,
            }
        elif marker == b"\xff\x52":
            _require(len(payload) >= 10, f"{label}: short COD marker")
            progression = PROGRESSIONS.get(payload[1])
            _require(progression is not None, f"{label}: unknown progression order")
            cod = {
                "progression": progression,
                "layers": struct.unpack(">H", payload[2:4])[0],
                "resolution_levels": payload[5] + 1,
                "reversible": payload[9] == 1,
            }
    _require(siz is not None and cod is not None, f"{label}: SIZ/COD markers required")
    return {**siz, **cod}


def inspect_jp2(path: Path) -> dict[str, Any]:
    with path.open("rb") as stream:
        return _inspect_jp2_stream(stream, path)


def _verify_extracted_safe(snapshot: BinaryIO, path: Path, spec: dict[str, Any]) -> dict[str, Any]:
    root = path.parent
    _require(root.name == spec["id"], f"{path}: extracted SAFE identity mismatch")
    records = _safe_payload_records(
        snapshot.read(), path.name, path,
        {"checksum_algorithm": "SHA3-256", "expected_records": spec["esa_records"]},
    )
    extras = spec["unlisted_members"]
    expected_names = [path.name, *(name for name, _, _ in records), *(item["name"] for item in extras)]
    keys = [_portable_name_key(name, f"{path} SAFE member") for name in expected_names]
    _require(len(keys) == len(set(keys)), f"{path}: platform-colliding SAFE members")
    files = set()
    for member in root.rglob("*"):
        _require(not member.is_symlink(), f"{member}: SAFE member is redirected")
        if not member.is_dir():
            files.add(member.relative_to(root).as_posix())
    _require(
        len(files) == spec["expected_records"] and files == set(expected_names),
        f"{path}: extracted SAFE member set mismatch",
    )
    _require(set(spec["required_members"]) <= files, f"{path}: required SAFE members are missing")
    observed = [{"path": str(path), "bytes": snapshot.tell()}]
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    for name, size, digest in records:
        member = _checked_destination(root, name, create_parents=False)
        with os.fdopen(os.open(member, flags), "rb") as stream:
            status = os.fstat(stream.fileno())
            _require(stat.S_ISREG(status.st_mode), f"{member}: SAFE member must be a regular file")
            _require(status.st_size == size, f"{member}: SAFE size mismatch")
            _require(
                hashlib.file_digest(stream, "sha3_256").hexdigest() == digest,
                f"{member}: SAFE SHA3-256 mismatch",
            )
        observed.append({"path": str(member), "bytes": size, "sha3_256": digest})
    for item in extras:
        member = _checked_destination(root, item["name"], create_parents=False)
        observed.append(_verify_asset_path(member, {**item, "id": item["name"]}))
    total = sum(member["bytes"] for member in observed)
    _require(total == spec["expected_payload_bytes"], f"{path}: SAFE payload byte count mismatch")
    return {
        "id": spec["id"],
        "product_root": str(root),
        "inventory_records": len(files),
        "inventory_payload_bytes": total,
        "verified_payload_bytes": total,
        "required_members": observed,
    }


def _verify_materialized_product(
    snapshot: BinaryIO, path: Path, spec: dict[str, Any]
) -> dict[str, Any]:
    snapshot.seek(0)
    if spec.get("format") == "esa-safe":
        return _verify_extracted_safe(snapshot, path, spec)
    try:
        manifest = json.load(snapshot)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ContractError(f"{path}: invalid corpus manifest") from error
    _require(
        isinstance(manifest, dict) and manifest.get("schema_version") == 1,
        f"{path}: unexpected corpus manifest schema",
    )
    products = manifest.get("products")
    _require(isinstance(products, list), f"{path}: corpus products must be a list")
    matches = [
        product
        for product in products
        if isinstance(product, dict) and product.get("id") == spec["id"]
    ]
    _require(len(matches) == 1, f"{path}: corpus product identity mismatch")
    product = matches[0]
    files = product.get("files")
    _require(
        isinstance(files, list) and files, f"{path}: corpus inventory must be nonempty"
    )
    _require(
        len(files) == product.get("file_count") == spec["expected_records"],
        f"{path}: corpus record count mismatch",
    )
    members: dict[str, dict[str, Any]] = {}
    keys: set[str] = set()
    for member in files:
        _require(isinstance(member, dict), f"{path}: corpus member must be an object")
        name = member.get("path")
        key = _portable_name_key(name, f"{path} corpus member")
        _require(key not in keys, f"{path}: platform-colliding corpus members")
        keys.add(key)
        _require(
            isinstance(member.get("size"), int) and member["size"] > 0,
            f"{path}:{name}: positive member size required",
        )
        _require(
            isinstance(member.get("sha256"), str)
            and SHA256_RE.fullmatch(member["sha256"]) is not None,
            f"{path}:{name}: member SHA-256 required",
        )
        members[name] = {
            "id": name,
            "bytes": member["size"],
            "sha256": member["sha256"],
        }
    inventory_bytes = sum(member["bytes"] for member in members.values())
    _require(
        inventory_bytes == product.get("size") == spec["expected_payload_bytes"],
        f"{path}: corpus payload byte count mismatch",
    )
    required = spec["required_members"]
    _require(bool(required), f"{path}: required members must be nonempty")
    _require(
        set(required) <= members.keys(),
        f"{path}: required member missing from corpus inventory",
    )
    observations = [
        _verify_asset_path(
            _checked_destination(
                path.parent, f"{spec['id']}/{name}", create_parents=False
            ),
            members[name],
        )
        for name in required
    ]
    return {
        "id": spec["id"],
        "product_root": str(path.parent / spec["id"]),
        "inventory_records": len(files),
        "inventory_payload_bytes": inventory_bytes,
        "verified_payload_bytes": sum(member["bytes"] for member in observations),
        "required_members": observations,
    }


def _verify_asset_path(path: Path, asset: dict[str, Any]) -> dict[str, Any]:
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ContractError(f"cannot open acquired asset {path}: {error}") from error
    try:
        status = os.fstat(descriptor)
        _require(stat.S_ISREG(status.st_mode), f"{path}: asset is not a regular file")
        with os.fdopen(descriptor, "rb") as stream:
            descriptor = -1
            size = status.st_size
            _require(size == asset["bytes"], f"{path}: size {size} != {asset['bytes']}")
            with _authenticated_snapshot(stream, asset, path) as (snapshot, digests):
                archive_observed = _verify_archive_members(snapshot, path, asset)
                observed: dict[str, Any] = {
                    "id": asset["id"],
                    "path": str(path),
                    "bytes": size,
                    "sha256": digests["sha256"],
                    "verification_io": {
                        **VERIFICATION_RECEIPT_SCHEMA,
                        "temporary_snapshot_bytes": size,
                    },
                    **archive_observed,
                }
                expected_jp2 = asset.get("jpeg2000")
                if expected_jp2 is not None:
                    snapshot.seek(0)
                    actual_jp2 = _inspect_jp2_stream(snapshot, path)
                    _require(
                        actual_jp2 == expected_jp2,
                        f"{path}: JP2 structure mismatch: {actual_jp2}",
                    )
                    observed["jpeg2000"] = actual_jp2
                if "materialized_product" in asset:
                    observed["materialized_product"] = _verify_materialized_product(
                        snapshot, path, asset["materialized_product"]
                    )
                return observed
    except OSError as error:
        raise ContractError(f"cannot read acquired asset {path}: {error}") from error
    finally:
        if descriptor >= 0:
            os.close(descriptor)


def verify_asset(output: Path, asset: dict[str, Any]) -> dict[str, Any]:
    path = _checked_destination(output, asset["path"], create_parents=False)
    return _verify_asset_path(path, asset)


def download_asset(output: Path, asset: dict[str, Any]) -> dict[str, Any]:
    _require(
        not asset.get("local_only", False),
        f"{asset['id']}: local-only asset cannot be downloaded",
    )
    destination = _checked_destination(output, asset["path"], create_parents=True)
    if destination.is_file():
        try:
            return _verify_asset_path(destination, asset)
        except ContractError:
            pass
    last_error: Exception | None = None
    for url in asset["urls"]:
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent, prefix=f".{destination.name}.", suffix=".part", delete=False
            ) as target:
                temporary = Path(target.name)
                request = urllib.request.Request(url, headers={"User-Agent": "cugeo-raster fixture acquisition/1"})
                with urllib.request.urlopen(request, timeout=120) as source:
                    remaining = asset["bytes"]
                    while chunk := source.read(min(1024 * 1024, remaining + 1)):
                        _require(
                            len(chunk) <= remaining,
                            f"{asset['id']}: response exceeds declared {asset['bytes']} bytes",
                        )
                        target.write(chunk)
                        remaining -= len(chunk)
            observed = _verify_asset_path(temporary, asset)
            _checked_destination(output, asset["path"], create_parents=False)
            temporary.replace(destination)
            observed["path"] = str(destination)
            return observed
        except (OSError, urllib.error.URLError, ContractError) as error:
            last_error = error
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    raise ContractError(f"failed to acquire {asset['id']}: {last_error}")


def _selected_assets(dataset: dict[str, Any], requested: list[str]) -> list[dict[str, Any]]:
    assets = {asset["id"]: asset for asset in dataset["assets"]}
    if not requested:
        return list(assets.values())
    unknown = sorted(set(requested) - assets.keys())
    _require(not unknown, f"{dataset['id']}: unknown assets: {', '.join(unknown)}")
    return [assets[identifier] for identifier in requested]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--dataset", action="append", default=[])
    parser.add_argument("--asset", action="append", default=[])
    parser.add_argument(
        "--local-file",
        type=Path,
        help="verify one selected asset at this local path; materialized members are relative to its parent",
    )
    parser.add_argument(
        "--accept-restricted",
        action="store_true",
        help="acknowledge that a selected dataset is external-only and not cleared for redistribution",
    )
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-contract", action="store_true")
    action.add_argument("--list", action="store_true")
    action.add_argument("--download", action="store_true")
    action.add_argument("--verify-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        contract = load_contract(args.manifest)
        validate_contract(contract)
        indexed = datasets_by_id(contract)
        requested = args.dataset or list(indexed)
        unknown = sorted(set(requested) - indexed.keys())
        _require(not unknown, f"unknown datasets: {', '.join(unknown)}")
        selected = [indexed[identifier] for identifier in requested]
        if args.local_file is not None:
            _require(args.verify_only, "--local-file requires --verify-only")
            _require(
                len(selected) == 1 and len(args.asset) == 1,
                "--local-file requires exactly one --dataset and one --asset",
            )
        if args.check_contract:
            print(f"validated {args.manifest}: {len(contract['datasets'])} dataset contract(s)")
            return 0
        if args.list:
            print(
                json.dumps(
                    {
                        "source_input_readiness_semantics": contract[
                            "qualification_eligibility_semantics"
                        ],
                        "verification_receipt_schema": contract[
                            "verification_receipt_schema"
                        ],
                        "datasets": [
                            {
                                "id": dataset["id"],
                                "state": dataset["state"],
                                "source_input_ready": dataset[
                                    "qualification_eligible"
                                ],
                                "assets": [
                                    {
                                        "id": asset["id"],
                                        "local_file_verifiable": True,
                                        "expected_temporary_snapshot_bytes": asset[
                                            "bytes"
                                        ],
                                        "verification_io_policy": contract[
                                            "verification_receipt_schema"
                                        ],
                                    }
                                    for asset in dataset["assets"]
                                ],
                                "blockers": dataset["blockers"],
                            }
                            for dataset in selected
                        ],
                    },
                    indent=2,
                    sort_keys=True,
                )
            )
            return 0
        output = args.output_dir or Path(
            os.environ.get("CUGEO_RASTER_PRODUCT_DATA_DIR", str(DEFAULT_OUTPUT))
        )
        records: list[dict[str, Any]] = []
        for dataset in selected:
            if dataset["licensing"]["redistribution"] == "not-cleared" and not args.accept_restricted:
                raise ContractError(
                    f"{dataset['id']} is not cleared for redistribution; pass --accept-restricted "
                    "only for authorized external evaluation"
                )
            assets = _selected_assets(dataset, args.asset)
            if args.local_file is not None:
                local_path = _absolute_without_resolving(args.local_file)
                _reject_symlink_components(
                    local_path, "local asset", leaf_must_be_directory=False
                )
                observations = [_verify_asset_path(local_path, assets[0])]
            else:
                observations = [
                    download_asset(output, asset) if args.download else verify_asset(output, asset)
                    for asset in assets
                ]
            records.append(
                {
                    "dataset": dataset["id"],
                    "source_input_ready": dataset["qualification_eligible"],
                    "assets": observations,
                }
            )
        print(
            json.dumps(
                {
                    "source_input_readiness_semantics": contract[
                        "qualification_eligibility_semantics"
                    ],
                    "verification_receipt_schema": contract[
                        "verification_receipt_schema"
                    ],
                    "results": records,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    except ContractError as error:
        print(f"product input acquisition failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
