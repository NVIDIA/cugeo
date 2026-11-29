#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the tiny GT1 TIFF codec matrix with the system GDAL oracle."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
from osgeo import gdal


WIDTH = 19
HEIGHT = 17
BANDS = 3
BASE_REVISION = "82c16ba1df510b74643bf02629c13ea0c3fc0f2b"
SCHEMA = "https://curaster.local/schemas/fixture-oracle-manifest-v1.json"
EXPECTED_GDAL_RELEASE = "3.8.4"
EXPECTED_LIBTIFF_PREFIX = "LIBTIFF, Version 4.5.1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path: Path, base: Path, media_type: str) -> dict[str, str]:
    return {
        "path": Path(os.path.relpath(path, base)).as_posix(),
        "sha256": sha256(path),
        "media_type": media_type,
    }


def pixels() -> np.ndarray:
    y, x = np.indices((HEIGHT, WIDTH), dtype=np.uint16)
    return np.stack([1000 * (band + 1) + 31 * y + 7 * x for band in range(BANDS)], axis=2)


def verified_libtiff_identity(metadata: str | None) -> str:
    if not metadata:
        raise RuntimeError("the running GTiff driver does not report LIBTIFF identity")
    first_line = metadata.splitlines()[0]
    if first_line != EXPECTED_LIBTIFF_PREFIX:
        raise RuntimeError(
            f"fixture recipe requires {EXPECTED_LIBTIFF_PREFIX!r}, found {first_line!r}"
        )
    return first_line


def oracle_identity() -> dict[str, str]:
    version = gdal.VersionInfo("--version")
    release = gdal.VersionInfo("RELEASE_NAME")
    if release != EXPECTED_GDAL_RELEASE:
        raise RuntimeError(
            f"fixture recipe requires GDAL {EXPECTED_GDAL_RELEASE}, found {version}"
        )
    driver = gdal.GetDriverByName("GTiff")
    if driver is None or driver.ShortName != "GTiff":
        raise RuntimeError("the running GDAL does not expose the GTiff driver")
    libtiff = verified_libtiff_identity(driver.GetMetadataItem("LIBTIFF"))
    return {
        "gdal": version,
        "driver": driver.ShortName,
        "libtiff": libtiff,
    }


def open_gtiff(path: Path):
    dataset = gdal.Open(str(path))
    if dataset is None:
        raise RuntimeError(f"GDAL could not reopen {path}")
    observed = dataset.GetDriver().ShortName
    if observed != "GTiff":
        raise RuntimeError(f"driver substitution for {path}: expected GTiff, found {observed}")
    return dataset


def observe_corrupt_failure(path: Path) -> dict[str, str]:
    gdal.ErrorReset()
    dataset = open_gtiff(path)
    try:
        result = dataset.ReadAsArray()
    except RuntimeError:
        result = None
    error_type = gdal.GetLastErrorType()
    error_number = gdal.GetLastErrorNo()
    message = gdal.GetLastErrorMsg()
    if result is not None or error_type != gdal.CE_Failure:
        raise RuntimeError(
            f"GDAL did not report CE_Failure for corrupt fixture {path}: "
            f"type={error_type}, code={error_number}, message={message!r}"
        )
    stable_message = "TIFFReadEncodedTile() failed"
    if stable_message not in message:
        raise RuntimeError(
            f"GDAL corrupt error for {path} lacks {stable_message!r}: {message!r}"
        )
    return {
        "category": "CE_Failure",
        "code": str(error_number),
        "message_contains": stable_message,
    }


def classic_values(data: bytes, tag: int) -> list[int]:
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        raise ValueError("fixture generator expects classic TIFF")
    ifd = struct.unpack_from(endian + "I", data, 4)[0]
    count = struct.unpack_from(endian + "H", data, ifd)[0]
    sizes = {3: 2, 4: 4}
    for index in range(count):
        pos = ifd + 2 + 12 * index
        entry_tag, kind, length = struct.unpack_from(endian + "HHI", data, pos)
        if entry_tag != tag:
            continue
        size = sizes[kind]
        start = pos + 8 if size * length <= 4 else struct.unpack_from(endian + "I", data, pos + 8)[0]
        fmt = "H" if kind == 3 else "I"
        return list(struct.unpack_from(endian + fmt * length, data, start))
    raise ValueError(f"missing TIFF tag {tag}")


def corrupt_second_chunk(source: Path, destination: Path) -> None:
    data = bytearray(source.read_bytes())
    offsets = classic_values(data, 324 if b"tile" in source.name.encode() else 273)
    counts = classic_values(data, 325 if b"tile" in source.name.encode() else 279)
    if len(offsets) < 2 or counts[1] < 4:
        raise ValueError("compressed fixture chunk is unexpectedly short")
    start = offsets[1]
    data[start : start + counts[1]] = bytes(counts[1])
    destination.write_bytes(data)


def generate(output: Path) -> None:
    gdal.UseExceptions()
    identity = oracle_identity()
    output.mkdir(parents=True, exist_ok=True)
    oracle = output / "oracle_u16_c3.bip"
    source_pixels = pixels()
    matrix = []
    for codec in ("LZW", "DEFLATE"):
        for organization in ("strip", "tile"):
            for byte_order in ("LITTLE", "BIG"):
                predictor = 2 if ((organization == "tile") ^ (byte_order == "BIG")) else 1
                stem = f"{codec.lower()}_{organization}_{byte_order.lower()}_p{predictor}"
                path = output / f"{stem}.tif"
                options = [
                    "PROFILE=BASELINE",
                    f"COMPRESS={codec}",
                    f"PREDICTOR={predictor}",
                    "INTERLEAVE=PIXEL",
                    f"ENDIANNESS={byte_order}",
                    "BIGTIFF=NO",
                    "NUM_THREADS=1",
                ]
                if organization == "tile":
                    options += ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16"]
                    block = {"kind": "tile", "width": 16, "height": 16}
                else:
                    options += ["TILED=NO", "BLOCKYSIZE=6"]
                    block = {"kind": "strip", "width": WIDTH, "height": 6}
                dataset = gdal.GetDriverByName("GTiff").Create(
                    str(path), WIDTH, HEIGHT, BANDS, gdal.GDT_UInt16, options
                )
                if dataset is None:
                    raise RuntimeError(f"GTiff creation failed for {path}")
                for band in range(BANDS):
                    dataset.GetRasterBand(band + 1).WriteArray(source_pixels[:, :, band])
                dataset.FlushCache()
                dataset = None
                decoded = open_gtiff(path).ReadAsArray().transpose(1, 2, 0)
                if not np.array_equal(decoded, source_pixels):
                    raise RuntimeError(f"GDAL oracle mismatch for {path}")
                oracle_bytes = decoded.astype("<u2", copy=False).tobytes(order="C")
                if oracle.exists() and oracle.read_bytes() != oracle_bytes:
                    raise RuntimeError("fixture matrix produced inconsistent oracle pixels")
                oracle.write_bytes(oracle_bytes)
                matrix.append((stem, path, codec, organization, byte_order, predictor, block))

    corrupt_errors = {}
    for codec in ("lzw", "deflate"):
        source = output / f"{codec}_tile_little_p2.tif"
        corrupt = output / f"{codec}_tile_little_p2_corrupt.tif"
        corrupt_second_chunk(source, corrupt)
        corrupt_errors[codec] = observe_corrupt_failure(corrupt)

    write_manifest(output, oracle, matrix, identity, corrupt_errors)


def write_manifest(
    output: Path,
    oracle: Path,
    matrix: list[tuple],
    identity: dict[str, str],
    corrupt_errors: dict[str, dict[str, str]],
) -> None:
    generator = Path(__file__).resolve()
    root_license = generator.parents[1] / "LICENSE"
    fixtures = []
    common_source = {
        "id": "gt1-deterministic-u16-c3",
        "file": record(oracle, output, "application/octet-stream"),
        "provenance": {
            "kind": "first-party",
            "origin": "scripts/generate_portable_tiff_fixtures.py",
            "revision": BASE_REVISION,
            "retrieved_on": "2026-09-16",
            "description": "Deterministic 19x17 UInt16 C3 ramp generated without random input.",
        },
        "license": {
            "name": "Apache-2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0",
            "record": record(root_license, output, "text/plain"),
            "redistribution": "allowed-with-notice",
            "required_notice": "Licensed under the Apache License, Version 2.0.",
        },
    }
    generator_input = record(generator, output, "text/x-python")
    oracle_input = record(oracle, output, "application/octet-stream")
    for stem, path, codec, organization, byte_order, predictor, block in matrix:
        fixtures.append(
            {
                "id": f"tiff.gt1-{stem.replace('_', '-')}",
                "artifact": record(path, output, "image/tiff"),
                "source": common_source,
                "recipe": {
                    "kind": "generation",
                    "id": "gt1-gdal-tiff-matrix-v1",
                    "version": "1.0.0",
                    "seed": 0,
                    "tool": {"name": "GDAL GTiff", "version": identity["gdal"]},
                    "command": [
                        "python3",
                        "scripts/generate_portable_tiff_fixtures.py",
                        "--output",
                        "tests/data/portable_tiff",
                    ],
                    "options": {
                        "compression": codec,
                        "organization": organization,
                        "byte_order": byte_order.lower(),
                        "predictor": predictor,
                        "dimensions": [WIDTH, HEIGHT, BANDS],
                    },
                    "inputs": [generator_input, oracle_input],
                },
                "structure": {
                    "format_family": "tiff",
                    "container": "classic-tiff",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "components": BANDS,
                    "dtype": "uint16",
                    "sample_bits": 16,
                    "byte_order": byte_order.lower(),
                    "interleave": "pixel",
                    "organization": organization,
                    "block": block,
                    "compression": codec.lower(),
                    "predictor": "horizontal" if predictor == 2 else "none",
                    "levels": 1,
                    "source_window": [0, 0, WIDTH, HEIGHT],
                    "metadata": {"authority": "native-tiff-parser", "edge_block": True},
                },
                "oracle": {
                    "producer": {"name": "GDAL GTiff", "version": identity["gdal"]},
                    "driver": {"required": "GTiff", "observed": identity["driver"]},
                    "options": {
                        "layout": "BIP",
                        "sample_byte_order": "little-endian",
                        "linked_libtiff": identity["libtiff"],
                    },
                    "pixels": record(oracle, output, "application/octet-stream"),
                    "status": None,
                    "expected_error": None,
                },
                "expectation": {
                    "support_classification": "required",
                    "outcome": "success",
                    "failure_phase": None,
                    "destination_mutation": "expected-output",
                },
            }
        )

    for codec in ("lzw", "deflate"):
        source = output / f"{codec}_tile_little_p2.tif"
        corrupt = output / f"{codec}_tile_little_p2_corrupt.tif"
        item = json.loads(json.dumps(next(f for f in fixtures if f["artifact"]["path"] == source.name)))
        item["id"] += "-corrupt"
        item["artifact"] = record(corrupt, output, "image/tiff")
        item["source"]["file"] = record(source, output, "image/tiff")
        item["recipe"]["kind"] = "mutation"
        item["recipe"]["id"] = "gt1-zero-second-compressed-chunk-v1"
        item["recipe"]["inputs"] = [record(source, output, "image/tiff"), generator_input]
        item["recipe"]["options"]["mutation"] = "zero-second-compressed-chunk"
        item["oracle"]["pixels"] = None
        item["oracle"]["expected_error"] = corrupt_errors[codec]
        item["expectation"] = {
            "support_classification": "required",
            "outcome": "failure",
            "failure_phase": "execute",
            "destination_mutation": "permitted-after-enqueue",
        }
        fixtures.append(item)

    manifest = {
        "$schema": SCHEMA,
        "manifest_type": "curaster-fixture-oracle-manifest",
        "schema_version": 1,
        "fixtures": fixtures,
    }
    (output / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    generate(parser.parse_args().output.resolve())
