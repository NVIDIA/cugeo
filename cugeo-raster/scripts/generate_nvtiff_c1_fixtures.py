#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate the tiled UInt16 C1 Deflate/predictor-2 nvTIFF fixtures with GDAL."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
from pathlib import Path

import numpy as np
from osgeo import gdal


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "tests/data/nvtiff_c1"
SCHEMA = "https://curaster.local/schemas/fixture-oracle-manifest-v1.json"
EXPECTED_GDAL_RELEASE = "3.8.4"
EXPECTED_LIBTIFF_PREFIX = "LIBTIFF, Version 4.5.1"
RETRIEVED_ON = "2026-09-28"

# stem: (width, height, tile, compression, predictor, photometric)
POSITIVE = {
    "deflate_tile16_p2": (83, 71, 16, "DEFLATE", 2, "MINISBLACK"),
    "deflate_tile256_p2": (300, 280, 256, "DEFLATE", 2, "MINISBLACK"),
}
NEGATIVE = {
    "deflate_tile16_p1": (83, 71, 16, "DEFLATE", 1, "MINISBLACK"),
    "lzw_tile16_p2": (83, 71, 16, "LZW", 2, "MINISBLACK"),
    "deflate_tile16_p2_miniswhite": (83, 71, 16, "DEFLATE", 2, "MINISWHITE"),
    "deflate_bigtiff_tile64x32_p2": (300, 280, 64, "DEFLATE", 2, "MINISBLACK"),
}
# stem: (tile height, BigTIFF) when they differ from a square classic TIFF.
LAYOUT = {"deflate_bigtiff_tile64x32_p2": (32, True)}
WINDOWS = {
    "deflate_tile16_p2": {
        "full": [0, 0, 83, 71],
        "odd_roi": [5, 3, 41, 29],
        "tile_crossing_roi": [15, 15, 18, 34],
        "edge_roi": [64, 48, 19, 23],
    },
    "deflate_tile256_p2": {
        "full": [0, 0, 300, 280],
        "odd_roi": [17, 23, 101, 77],
        "tile_crossing_roi": [250, 250, 13, 11],
        "edge_roi": [256, 256, 44, 24],
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def record(path: Path, base: Path, media_type: str) -> dict[str, str]:
    return {
        "path": Path(os.path.relpath(path, base)).as_posix(),
        "sha256": sha256(path),
        "media_type": media_type,
    }


def pixels(width: int, height: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.uint32)
    ripple = (x * 2654435761 + y * 40503 + x * y * 97) % 61
    return (1000 + 13 * x + 29 * y + ripple).astype(np.uint16)


def oracle_identity() -> dict[str, str]:
    version = gdal.VersionInfo("--version")
    if gdal.VersionInfo("RELEASE_NAME") != EXPECTED_GDAL_RELEASE:
        raise RuntimeError(f"fixture recipe requires GDAL {EXPECTED_GDAL_RELEASE}, found {version}")
    driver = gdal.GetDriverByName("GTiff")
    libtiff = (driver.GetMetadataItem("LIBTIFF") or "").splitlines()[0]
    if libtiff != EXPECTED_LIBTIFF_PREFIX:
        raise RuntimeError(f"fixture recipe requires {EXPECTED_LIBTIFF_PREFIX!r}, found {libtiff!r}")
    return {"gdal": version, "driver": driver.ShortName, "libtiff": libtiff}


def open_gtiff(path: Path):
    dataset = gdal.Open(str(path))
    if dataset is None or dataset.GetDriver().ShortName != "GTiff":
        raise RuntimeError(f"GDAL GTiff could not reopen {path}")
    return dataset


def create(path: Path, spec: tuple) -> np.ndarray:
    width, height, tile, codec, predictor, photometric = spec
    tile_height, bigtiff = LAYOUT.get(path.stem, (tile, False))
    options = [
        "PROFILE=BASELINE",
        f"COMPRESS={codec}",
        f"PREDICTOR={predictor}",
        f"PHOTOMETRIC={photometric}",
        "ENDIANNESS=LITTLE",
        f"BIGTIFF={'YES' if bigtiff else 'NO'}",
        "TILED=YES",
        f"BLOCKXSIZE={tile}",
        f"BLOCKYSIZE={tile_height}",
        "NUM_THREADS=1",
    ]
    dataset = gdal.GetDriverByName("GTiff").Create(
        str(path), width, height, 1, gdal.GDT_UInt16, options
    )
    source = pixels(width, height)
    dataset.GetRasterBand(1).WriteArray(source)
    dataset.FlushCache()
    dataset = None
    decoded = open_gtiff(path).ReadAsArray()
    if not np.array_equal(decoded, source):
        raise RuntimeError(f"GDAL oracle mismatch for {path}")
    return decoded


def ifd_entry(data: bytes | bytearray, tag: int) -> tuple[int, int, int, int]:
    if data[:4] != b"II*\x00":
        raise ValueError("fixture generator expects little-endian classic TIFF")
    ifd = struct.unpack_from("<I", data, 4)[0]
    for index in range(struct.unpack_from("<H", data, ifd)[0]):
        position = ifd + 2 + 12 * index
        entry_tag, kind, count = struct.unpack_from("<HHI", data, position)
        if entry_tag == tag:
            return position, kind, count, struct.unpack_from("<I", data, position + 8)[0]
    raise ValueError(f"missing TIFF tag {tag}")


def rewrite_compression_code(source: Path, destination: Path, code: int) -> None:
    data = bytearray(source.read_bytes())
    position, kind, count, _ = ifd_entry(data, 259)
    if kind != 3 or count != 1:
        raise ValueError("unexpected Compression tag encoding")
    struct.pack_into("<H", data, position + 8, code)
    destination.write_bytes(data)


def corrupt_second_tile(source: Path, destination: Path) -> None:
    data = bytearray(source.read_bytes())
    def second(tag: int) -> tuple[int, int]:
        _, kind, count, values_at = ifd_entry(data, tag)
        size, fmt = {3: (2, "<H"), 4: (4, "<I")}[kind]
        if count * size <= 4:
            raise ValueError("fixture generator expects more than one tile")
        return count, struct.unpack_from(fmt, data, values_at + size)[0]

    count, start = second(324)
    _, length = second(325)
    if count < 2 or length < 4:
        raise ValueError("compressed fixture tile is unexpectedly short")
    data[start : start + length] = bytes(length)
    destination.write_bytes(data)


def observe_corrupt_failure(path: Path) -> dict[str, str]:
    gdal.ErrorReset()
    dataset = open_gtiff(path)
    try:
        result = dataset.ReadAsArray()
    except RuntimeError:
        result = None
    message = gdal.GetLastErrorMsg()
    if result is not None or gdal.GetLastErrorType() != gdal.CE_Failure:
        raise RuntimeError(f"GDAL did not fail on corrupt fixture {path}: {message!r}")
    stable = "TIFFReadEncodedTile() failed"
    if stable not in message:
        raise RuntimeError(f"GDAL corrupt error for {path} lacks {stable!r}: {message!r}")
    return {"category": "CE_Failure", "code": str(gdal.GetLastErrorNo()), "message_contains": stable}


def generate(output: Path) -> None:
    gdal.UseExceptions()
    identity = oracle_identity()
    output.mkdir(parents=True, exist_ok=True)
    generated = {}
    for stem, spec in {**POSITIVE, **NEGATIVE}.items():
        path = output / f"{stem}.tif"
        decoded = create(path, spec)
        oracle = output / f"{stem}.u16"
        oracle.write_bytes(decoded.astype("<u2", copy=False).tobytes(order="C"))
        generated[stem] = (path, oracle, spec)

    code32946 = output / "deflate32946_tile16_p2.tif"
    rewrite_compression_code(generated["deflate_tile16_p2"][0], code32946, 32946)
    decoded = open_gtiff(code32946).ReadAsArray()
    if not np.array_equal(decoded, pixels(83, 71)):
        raise RuntimeError("GDAL oracle mismatch for the Compression=32946 fixture")
    corrupt = output / "deflate_tile16_p2_corrupt.tif"
    corrupt_second_tile(generated["deflate_tile16_p2"][0], corrupt)
    corrupt_error = observe_corrupt_failure(corrupt)

    windows = {}
    for stem in POSITIVE:
        dataset = open_gtiff(generated[stem][0])
        windows[stem] = {}
        for name, window in WINDOWS[stem].items():
            values = dataset.GetRasterBand(1).ReadAsArray(*window).astype("<u2", copy=False)
            windows[stem][name] = {
                "window": window,
                "sha256": hashlib.sha256(values.tobytes(order="C")).hexdigest(),
            }
    oracle_document = {
        "schema_version": 1,
        "producer": identity["gdal"],
        "layout": "little-endian uint16 tight row-major",
        "fixtures": {
            f"{stem}.tif": {"sha256": sha256(generated[stem][0]), "windows": windows[stem]}
            for stem in POSITIVE
        },
    }
    oracle_document["fixtures"][code32946.name] = {
        "sha256": sha256(code32946),
        "windows": windows["deflate_tile16_p2"],
    }
    (output / "oracle_windows_v1.json").write_text(json.dumps(oracle_document, indent=2) + "\n")
    write_manifest(output, generated, code32946, corrupt, corrupt_error, identity)


def write_manifest(output, generated, code32946, corrupt, corrupt_error, identity) -> None:
    generator = Path(__file__).resolve()
    generator_input = record(generator, output, "text/x-python")
    command = ["python3", "scripts/generate_nvtiff_c1_fixtures.py"]
    fixtures = []

    def fixture(identifier, artifact, spec, oracle, *, compression_code=8, expectation=None,
                expected_error=None, kind="generation", inputs=None, source_file=None):
        width, height, tile, codec, predictor, photometric = spec
        tile_height, bigtiff = LAYOUT.get(artifact.stem, (tile, False))
        return {
            "id": identifier,
            "artifact": record(artifact, output, "image/tiff"),
            "source": {
                "id": "nvtiff-c1-deterministic-u16",
                "file": source_file or record(oracle, output, "application/octet-stream"),
                "provenance": {
                    "kind": "first-party",
                    "origin": "scripts/generate_nvtiff_c1_fixtures.py",
                    "revision": "working-tree-2026-09-28",
                    "retrieved_on": RETRIEVED_ON,
                    "description": "Deterministic UInt16 C1 ramp with arithmetic ripple; no random input.",
                },
                "license": {
                    "name": "Apache-2.0",
                    "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "record": record(ROOT / "LICENSE", output, "text/plain"),
                    "redistribution": "allowed-with-notice",
                    "required_notice": "Licensed under the Apache License, Version 2.0.",
                },
            },
            "recipe": {
                "kind": kind,
                "id": "nvtiff-c1-gdal-tiff-v1" if kind == "generation" else "nvtiff-c1-tag-mutation-v1",
                "version": "1.0.0",
                "seed": 0,
                "tool": {"name": "GDAL GTiff", "version": identity["gdal"]},
                "command": command,
                "options": {
                    "compression": codec,
                    "compression_code": compression_code,
                    "organization": "tile",
                    "byte_order": "little",
                    "predictor": predictor,
                    "photometric": photometric.lower(),
                    "dimensions": [width, height, 1],
                },
                "inputs": inputs or [generator_input],
            },
            "structure": {
                "format_family": "tiff",
                "container": "bigtiff" if bigtiff else "classic-tiff",
                "width": width,
                "height": height,
                "components": 1,
                "dtype": "uint16",
                "sample_bits": 16,
                "byte_order": "little",
                "interleave": "pixel",
                "organization": "tile",
                "block": {"kind": "tile", "width": tile, "height": tile_height},
                "compression": codec.lower(),
                "predictor": "horizontal" if predictor == 2 else "none",
                "levels": 1,
                "source_window": [0, 0, width, height],
                "metadata": {"authority": "native-tiff-parser", "edge_block": True},
            },
            "oracle": {
                "producer": {"name": "GDAL GTiff", "version": identity["gdal"]},
                "driver": {"required": "GTiff", "observed": identity["driver"]},
                "options": {
                    "layout": "row-major",
                    "sample_byte_order": "little-endian",
                    "linked_libtiff": identity["libtiff"],
                },
                "pixels": None if expected_error else record(oracle, output, "application/octet-stream"),
                "status": None,
                "expected_error": expected_error,
            },
            "expectation": expectation or {
                "support_classification": "required",
                "outcome": "success",
                "failure_phase": None,
                "destination_mutation": "expected-output",
            },
        }

    for stem, (path, oracle, spec) in generated.items():
        item = fixture(f"tiff.nvtiff-c1-{stem.replace('_', '-')}", path, spec, oracle)
        if stem in NEGATIVE:
            item["oracle"]["options"]["nvtiff_direct"] = "explicit-rejection"
        fixtures.append(item)
    base_path, base_oracle, base_spec = generated["deflate_tile16_p2"]
    base_record = record(base_path, output, "image/tiff")
    fixtures.append(fixture(
        "tiff.nvtiff-c1-deflate32946-tile16-p2", code32946, base_spec, base_oracle,
        compression_code=32946, kind="mutation", inputs=[base_record, generator_input],
        source_file=base_record,
    ))
    fixtures.append(fixture(
        "tiff.nvtiff-c1-deflate-tile16-p2-corrupt", corrupt, base_spec, base_oracle,
        kind="mutation", inputs=[base_record, generator_input], source_file=base_record,
        expected_error=corrupt_error,
        expectation={
            "support_classification": "required",
            "outcome": "failure",
            "failure_phase": "execute",
            "destination_mutation": "permitted-after-enqueue",
        },
    ))
    manifest = {
        "$schema": SCHEMA,
        "manifest_type": "curaster-fixture-oracle-manifest",
        "schema_version": 1,
        "fixtures": fixtures,
    }
    (output / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    generate(parser.parse_args().output.resolve())
