#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the frozen F1 GeoTIFF/JPEG2000 fixture corpus.

GDAL is an offline generator and oracle only.  Compact artifacts and compact
oracle windows are checked in; scalable artifacts are written below the
ignored ``benchmarks/data/generated`` tree while their recipes, identities,
structure, hashes, and oracle windows are tracked.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import pathlib
import shutil
import struct
import sys
import tempfile
from typing import Any

os.environ["GDAL_PAM_ENABLED"] = "NO"

import numpy as np
from osgeo import gdal, osr


ROOT = pathlib.Path(__file__).resolve().parents[1]
VERSION = "1.0.0"
SEED = 20260917
GDAL_RELEASE = "3.8.4"
COMPACT_OUTPUT = ROOT / "tests/data/f1"
SCALABLE_OUTPUT = ROOT / "benchmarks/data/generated/f1-corpus-v1"
SCALABLE_MANIFEST = ROOT / "benchmarks/data/f1-scalable-corpus-v1.json"
SCALABLE_ORACLES = COMPACT_OUTPUT / "scalable_oracles"
SCHEMA_ID = "https://cugeo-raster.local/schemas/f1-corpus-v1.json"

DTYPES: dict[str, tuple[int, Any, str, int]] = {
    "uint8": (gdal.GDT_Byte, np.uint8, "u1", 1),
    "uint16": (gdal.GDT_UInt16, np.uint16, "<u2", 2),
    "float32": (gdal.GDT_Float32, np.float32, "<f4", 4),
}

COMPACT_TIFF = (
    ("tiff-classic-le-strip-u8-c1-none", 73, 61, "uint8", 1, "classic-tiff", "little", "strip", "contiguous", "none", "none", False, "required", False),
    ("tiff-classic-be-tile-u8-c3-lzw-p2", 131, 99, "uint8", 3, "classic-tiff", "big", "tile", "contiguous", "lzw", "horizontal", False, "required", False),
    ("tiff-classic-le-strip-u8-c4-deflate-p2", 97, 83, "uint8", 4, "classic-tiff", "little", "strip", "contiguous", "deflate", "horizontal", False, "required", False),
    ("tiff-classic-be-tile-u16-c1-none", 129, 101, "uint16", 1, "classic-tiff", "big", "tile", "contiguous", "none", "none", False, "required", False),
    ("tiff-bigtiff-le-strip-u16-c3-lzw-p2-overview", 135, 103, "uint16", 3, "bigtiff", "little", "strip", "contiguous", "lzw", "horizontal", True, "required", False),
    ("tiff-classic-be-tile-u16-c4-deflate-p2", 127, 95, "uint16", 4, "classic-tiff", "big", "tile", "contiguous", "deflate", "horizontal", False, "required", False),
    ("tiff-classic-le-tile-f32-c1-deflate-p3", 133, 91, "float32", 1, "classic-tiff", "little", "tile", "contiguous", "deflate", "floating-point", False, "required", False),
    ("tiff-classic-le-tile-u16-c3-separate-lzw-p2", 139, 105, "uint16", 3, "classic-tiff", "little", "tile", "separate", "lzw", "horizontal", False, "required", False),
    ("tiff-probe-zstd-le-tile-u16-c3-p2", 137, 109, "uint16", 3, "classic-tiff", "little", "tile", "contiguous", "zstd", "horizontal", False, "qualified-candidate", False),
    ("tiff-probe-packbits-be-strip-u8-c1", 143, 111, "uint8", 1, "classic-tiff", "big", "strip", "contiguous", "packbits", "none", False, "qualified-candidate", False),
    ("tiff-probe-jpeg-le-tile-u8-c3", 145, 113, "uint8", 3, "classic-tiff", "little", "tile", "contiguous", "jpeg", "none", False, "qualified-candidate", True),
)

COMPACT_JP2 = (
    ("jp2-u8-c1-lrcp", 128, 96, "uint8", 1, "jp2", "LRCP", True, False),
    ("j2k-u8-c3-rlcp", 130, 98, "uint8", 3, "j2k", "RLCP", True, False),
    ("jp2-u8-c4-rpcl", 132, 100, "uint8", 4, "jp2", "RPCL", True, False),
    ("j2k-u16-c1-pcrl", 134, 102, "uint16", 1, "j2k", "PCRL", True, False),
    ("jp2-u16-c3-cprl", 136, 104, "uint16", 3, "jp2", "CPRL", True, False),
    ("j2k-u16-c4-lrcp", 138, 106, "uint16", 4, "j2k", "LRCP", True, False),
    ("jp2-lossy-u8-c3", 141, 107, "uint8", 3, "jp2", "LRCP", False, True),
)

SCALABLE_LANES = (
    ("tiff-small-2048-u16-c3-lzw", "tiff", 2048, "uint16", 3, "tile", "little", "lzw", "horizontal", "small"),
    ("tiff-medium-4096-u8-c4-deflate", "tiff", 4096, "uint8", 4, "strip", "big", "deflate", "horizontal", "medium"),
    ("tiff-large-8192-u16-c1-bigtiff", "tiff", 8192, "uint16", 1, "tile", "little", "none", "none", "large"),
    ("jp2-small-2048-u8-c3", "jp2", 2048, "uint8", 3, "tile", "not-applicable", "jpeg2000-reversible", "none", "small"),
    ("j2k-medium-4096-u16-c1", "j2k", 4096, "uint16", 1, "tile", "not-applicable", "jpeg2000-reversible", "none", "medium"),
    # 4096 is the product-native equivalent large JPEG2000 lane: it still
    # crosses 64 physical tiles and all selected code-block boundaries.
    ("jp2-large-product-native-4096-u8-c4", "jp2", 4096, "uint8", 4, "tile", "not-applicable", "jpeg2000-reversible", "none", "large"),
)


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def relative(path: pathlib.Path, base: pathlib.Path) -> str:
    return pathlib.Path(path).resolve().relative_to(base.resolve()).as_posix()


def repository_record(path: pathlib.Path, manifest_path: pathlib.Path) -> dict[str, Any]:
    return {
        "path": pathlib.Path(os.path.relpath(pathlib.Path(path).resolve(), manifest_path.parent.resolve())).as_posix(),
        "sha256": digest(path),
        "bytes": path.stat().st_size,
    }


def require_tools() -> dict[str, Any]:
    gdal.UseExceptions()
    release = gdal.VersionInfo("RELEASE_NAME")
    if release != GDAL_RELEASE:
        raise RuntimeError(f"requires GDAL {GDAL_RELEASE}, found {release}")
    gtiff = gdal.GetDriverByName("GTiff")
    jp2 = gdal.GetDriverByName("JP2OpenJPEG")
    if gtiff is None or gtiff.ShortName != "GTiff":
        raise RuntimeError("exact GTiff driver unavailable")
    if jp2 is None or jp2.ShortName != "JP2OpenJPEG":
        raise RuntimeError("exact JP2OpenJPEG driver unavailable")
    libtiff = (gtiff.GetMetadataItem("LIBTIFF") or "").splitlines()[0]
    if libtiff != "LIBTIFF, Version 4.5.1":
        raise RuntimeError(f"requires LIBTIFF 4.5.1, found {libtiff!r}")
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "gdal": gdal.VersionInfo("--version"),
        "gtiff_driver": "GTiff",
        "libtiff": libtiff,
        "jpeg2000_driver": "JP2OpenJPEG",
    }


def values(x: int, y: int, width: int, height: int, bands: int, dtype: str, step: int = 1) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.uint64)
    xx = xx * np.uint64(step) + x
    yy = yy * np.uint64(step) + y
    result = np.empty((height, width, bands), dtype=DTYPES[dtype][1])
    for band in range(bands):
        raw = xx * np.uint64(17 + band * 6) + yy * np.uint64(29 + band * 10) + np.uint64(SEED + band * 4093)
        raw ^= raw >> np.uint64(16)
        raw *= np.uint64(0x7FEB352D)
        raw ^= raw >> np.uint64(15)
        if dtype == "uint8":
            result[:, :, band] = (raw & np.uint64(0xFF)).astype(np.uint8)
        elif dtype == "uint16":
            result[:, :, band] = (raw & np.uint64(0xFFFF)).astype(np.uint16)
        else:
            result[:, :, band] = ((raw & np.uint64(0xFFFF)).astype(np.float32) / np.float32(32768.0)) - np.float32(1.0)
    return result


def overview_values(source_width: int, source_height: int, out_width: int, out_height: int, bands: int, dtype: str) -> np.ndarray:
    source = values(0, 0, source_width, source_height, bands, dtype)
    xs = np.floor(np.arange(out_width) * source_width / out_width + 0.5).astype(int)
    ys = np.floor(np.arange(out_height) * source_height / out_height + 0.5).astype(int)
    return source[ys[:, None], xs[None, :], :]


def write_blocks(dataset: Any, dtype: str, bands: int, block: int = 512) -> None:
    for y in range(0, dataset.RasterYSize, block):
        height = min(block, dataset.RasterYSize - y)
        for x in range(0, dataset.RasterXSize, block):
            width = min(block, dataset.RasterXSize - x)
            block_values = values(x, y, width, height, bands, dtype)
            for band in range(bands):
                dataset.GetRasterBand(band + 1).WriteArray(block_values[:, :, band], x, y)


def set_metadata(dataset: Any, bands: int, geospatial: bool, point: bool = False) -> None:
    if geospatial:
        spatial_ref = osr.SpatialReference()
        spatial_ref.ImportFromEPSG(32610)
        dataset.SetSpatialRef(spatial_ref)
        dataset.SetGeoTransform((496785.0, 30.0, 0.0, 5435415.0, 0.0, -30.0))
        dataset.SetMetadataItem("AREA_OR_POINT", "Point" if point else "Area")
    for band in range(1, bands + 1):
        raster_band = dataset.GetRasterBand(band)
        raster_band.SetNoDataValue(0)
        raster_band.SetScale(0.25)
        raster_band.SetOffset(-10.0)
        if bands in (3, 4):
            interpretations = (gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand, gdal.GCI_AlphaBand)
            raster_band.SetColorInterpretation(interpretations[band - 1])


def read_window(dataset: Any, dtype: str, window: tuple[int, int, int, int], level: int = 0) -> bytes:
    x, y, width, height = window
    if level == 0:
        array = dataset.ReadAsArray(x, y, width, height)
    else:
        planes = []
        for band in range(1, dataset.RasterCount + 1):
            overview = dataset.GetRasterBand(band).GetOverview(level - 1)
            if overview is None:
                raise RuntimeError(f"missing overview/resolution level {level}")
            planes.append(overview.ReadAsArray())
        array = np.stack(planes, axis=0)
    if dataset.RasterCount == 1:
        array = array[:, :, np.newaxis]
    else:
        array = np.moveaxis(array, 0, 2)
    return np.asarray(array, dtype=DTYPES[dtype][2]).tobytes(order="C")


def exact_metadata(dataset: Any) -> dict[str, Any]:
    transform = dataset.GetGeoTransform(can_return_null=True)
    projection = dataset.GetSpatialRef()
    return {
        "width": dataset.RasterXSize,
        "height": dataset.RasterYSize,
        "bands": dataset.RasterCount,
        "geotransform": list(transform) if transform else None,
        "crs_authority": projection.GetAuthorityCode(None) if projection else None,
        "area_or_point": dataset.GetMetadataItem("AREA_OR_POINT"),
        "nodata": [dataset.GetRasterBand(i).GetNoDataValue() for i in range(1, dataset.RasterCount + 1)],
        "scale": [dataset.GetRasterBand(i).GetScale() for i in range(1, dataset.RasterCount + 1)],
        "offset": [dataset.GetRasterBand(i).GetOffset() for i in range(1, dataset.RasterCount + 1)],
        "color_interpretation": [gdal.GetColorInterpretationName(dataset.GetRasterBand(i).GetColorInterpretation()) for i in range(1, dataset.RasterCount + 1)],
        "mask_flags": [dataset.GetRasterBand(i).GetMaskFlags() for i in range(1, dataset.RasterCount + 1)],
        "native_band_order": list(range(1, dataset.RasterCount + 1)),
        "radiometric_application": "none",
    }


def selection_record(kind: str, window: tuple[int, int, int, int], level: int, oracle_path: pathlib.Path, manifest_path: pathlib.Path, driver: str, exact_formula: bytes | None, oracle_basis: str = "seed-window") -> dict[str, Any]:
    record = {
        "kind": kind,
        "window": list(window),
        "level": level,
        "oracle": repository_record(oracle_path, manifest_path),
        "producer": {"name": "GDAL", "version": f"GDAL {GDAL_RELEASE}", "required_driver": driver, "observed_driver": driver},
        "layout": "little-endian-bip",
        "comparison_reference": None,
        "oracle_basis": {"kind": oracle_basis, "seed": SEED if oracle_basis == "seed-window" else None},
        "tolerance": {"kind": "exact", "absolute": 0.0, "relative_full_scale": 0.0, "psnr_db_min": None, "observed_max_absolute": 0.0, "observed_relative_full_scale": 0.0, "observed_psnr_db": None},
    }
    if exact_formula is not None:
        record["independent_formula_sha256"] = hashlib.sha256(exact_formula).hexdigest()
    else:
        record["independent_formula_sha256"] = None
    return record


def shared_manifest_fields(manifest_path: pathlib.Path, tools: dict[str, Any], corpus_kind: str) -> dict[str, Any]:
    generator = ROOT / "scripts/generate_f1_corpus.py"
    license_path = ROOT / "LICENSE"
    return {
        "$schema": SCHEMA_ID,
        "schema_version": 1,
        "manifest_type": "cugeo-raster-f1-corpus",
        "corpus_kind": corpus_kind,
        "corpus_id": f"f1-{corpus_kind}-v1",
        "seed": SEED,
        "generator": {"id": "cugeo-raster-f1-corpus", "version": VERSION, **repository_record(generator, manifest_path)},
        "source": {
            "kind": "first-party",
            "origin": "deterministic integer-coordinate formula in scripts/generate_f1_corpus.py",
            "revision": "f1-corpus-v1",
            "retrieved_on": "2026-09-17",
            "license": {"name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0", "redistribution": "allowed", "required_notice": None, "record": repository_record(license_path, manifest_path)},
        },
        "tools": tools,
        "access_contract": {
            "full": True,
            "square_windows": [256, 512, 1024],
            "odd_window": [513, 769],
            "locality": ["disjoint", "50-percent-overlap", "repeated"],
            "batch_sizes": [1, 8, 64],
            "physical_boundary_crossing_required": True,
            "automatic_overview_policy": False,
        },
        "tiff_codec_probes": {
            "driver": "GTiff",
            "advertised_compressions": ["DEFLATE", "JPEG", "LZW", "PACKBITS", "ZSTD"],
            "advertised_compressions_sha256": hashlib.sha256(b'["DEFLATE","JPEG","LZW","PACKBITS","ZSTD"]').hexdigest(),
            "results": [
                {"codec": "ZSTD", "advertised": True, "compact_fixture_id": "f1.tiff-probe-zstd-le-tile-u16-c3-p2", "classification": "qualified-candidate", "blocker": None},
                {"codec": "PACKBITS", "advertised": True, "compact_fixture_id": "f1.tiff-probe-packbits-be-strip-u8-c1", "classification": "qualified-candidate", "blocker": None},
                {"codec": "JPEG", "advertised": True, "compact_fixture_id": "f1.tiff-probe-jpeg-le-tile-u8-c3", "classification": "qualified-candidate", "blocker": None},
                {"codec": "JPEG2000", "advertised": False, "compact_fixture_id": None, "classification": "generator-unavailable", "blocker": "GDAL 3.8.4 GTiff backed by libtiff 4.5.1 does not advertise COMPRESS=JPEG2000; no fixture or oracle was fabricated."},
            ],
        },
    }


def tiff_options(container: str, byte_order: str, organization: str, planar: str, compression: str, predictor: str, height: int) -> list[str]:
    options = [
        f"BIGTIFF={'YES' if container == 'bigtiff' else 'NO'}",
        f"ENDIANNESS={byte_order.upper()}",
        f"INTERLEAVE={'BAND' if planar == 'separate' else 'PIXEL'}",
        f"COMPRESS={compression.upper()}",
        "NUM_THREADS=1",
    ]
    if organization == "tile":
        options += ["TILED=YES", "BLOCKXSIZE=64", "BLOCKYSIZE=64"]
    else:
        options += ["TILED=NO", f"BLOCKYSIZE={height}"]
    predictor_value = {"none": 1, "horizontal": 2, "floating-point": 3}[predictor]
    if predictor_value != 1:
        options.append(f"PREDICTOR={predictor_value}")
    if compression == "jpeg":
        options += ["PHOTOMETRIC=RGB", "JPEG_QUALITY=95", "JPEGTABLESMODE=0"]
    return options


def make_tiff(path: pathlib.Path, width: int, height: int, dtype: str, bands: int, container: str, byte_order: str, organization: str, planar: str, compression: str, predictor: str, overview: bool, point: bool = False) -> list[str]:
    options = tiff_options(container, byte_order, organization, planar, compression, predictor, height)
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), width, height, bands, DTYPES[dtype][0], options)
    if dataset is None:
        raise RuntimeError(f"failed to create {path}")
    set_metadata(dataset, bands, True, point)
    write_blocks(dataset, dtype, bands)
    if overview:
        dataset.BuildOverviews("NEAREST", [2])
    dataset.FlushCache()
    dataset = None
    return options


def source_dataset(path: pathlib.Path, width: int, height: int, dtype: str, bands: int) -> Any:
    dataset = gdal.GetDriverByName("GTiff").Create(str(path), width, height, bands, DTYPES[dtype][0], ["TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256", "COMPRESS=NONE"])
    if dataset is None:
        raise RuntimeError(f"failed to create temporary source {path}")
    set_metadata(dataset, bands, True)
    write_blocks(dataset, dtype, bands)
    dataset.FlushCache()
    dataset = None
    return gdal.OpenEx(str(path), gdal.OF_RASTER, allowed_drivers=["GTiff"])


def make_jpeg2000(path: pathlib.Path, source: Any, container: str, progression: str, reversible: bool) -> list[str]:
    options = [
        f"CODEC={'JP2' if container == 'jp2' else 'J2K'}",
        f"REVERSIBLE={'YES' if reversible else 'NO'}",
        f"QUALITY={'100' if reversible else '80'}",
        "RESOLUTIONS=5",
        "BLOCKXSIZE=64" if source.RasterXSize < 1024 else "BLOCKXSIZE=512",
        "BLOCKYSIZE=64" if source.RasterYSize < 1024 else "BLOCKYSIZE=512",
        "CODEBLOCK_WIDTH=32",
        "CODEBLOCK_HEIGHT=32",
        f"PROGRESSION={progression}",
        "YCC=NO",
        f"GeoJP2={'YES' if container == 'jp2' else 'NO'}",
        "GMLJP2=NO",
    ]
    output = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(str(path), source, strict=1, options=options)
    if output is None:
        raise RuntimeError(f"failed to create {path}")
    output.FlushCache()
    output = None
    return options


def write_oracle(dataset: Any, dtype: str, window: tuple[int, int, int, int], level: int, path: pathlib.Path) -> bytes:
    payload = read_window(dataset, dtype, window, level)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return payload


def component_structure(bits: int, bands: int) -> list[dict[str, Any]]:
    return [{"bits": bits, "signed": False, "x_sampling": 1, "y_sampling": 1} for _ in range(bands)]


def structure(format_family: str, container: str, width: int, height: int, dtype: str, bands: int, byte_order: str, organization: str, planar: str, compression: str, predictor: str, levels: int, block: tuple[int, int], *, progression: str | None = None, code_block: tuple[int, int] | None = None, wavelet_transform: str | None = None, quality: int | None = None, geo_jp2: bool | None = None, gml_jp2: bool | None = None) -> dict[str, Any]:
    return {
        "format_family": format_family,
        "container": container,
        "width": width,
        "height": height,
        "dtype": dtype,
        "sample_bits": DTYPES[dtype][3] * 8,
        "components": bands,
        "byte_order": byte_order,
        "organization": organization,
        "planar_configuration": planar,
        "compression": compression,
        "predictor": predictor,
        "levels": levels,
        "block": list(block),
        "component_structure": component_structure(DTYPES[dtype][3] * 8, bands),
        "progression": progression,
        "code_block": list(code_block) if code_block else None,
        "wavelet_transform": wavelet_transform,
        "quality": quality,
        "geo_jp2": geo_jp2,
        "gml_jp2": gml_jp2,
    }


def expectation(outcome: str = "success", phase: str | None = None, mutation: str = "expected-output", category: str | None = None, message: str | None = None, classification: str = "required") -> dict[str, Any]:
    return {
        "support_classification": classification if outcome == "success" else "explicit-rejection",
        "outcome": outcome,
        "failure_phase": phase,
        "destination_mutation": mutation,
        "expected_error": None if outcome == "success" else {"category": category, "message_contains": message},
    }


def compact_positive_records(output: pathlib.Path, manifest_path: pathlib.Path) -> list[dict[str, Any]]:
    fixtures: list[dict[str, Any]] = []
    for lane in COMPACT_TIFF:
        identifier, width, height, dtype, bands, container, endian, organization, planar, compression, predictor, has_overview, classification, lossy = lane
        artifact = output / f"{identifier}.tif"
        options = make_tiff(artifact, width, height, dtype, bands, container, endian, organization, planar, compression, predictor, has_overview, identifier == "tiff-classic-be-tile-u8-c3-lzw-p2")
        dataset = gdal.OpenEx(str(artifact), gdal.OF_RASTER, allowed_drivers=["GTiff"])
        selections = [("full", (0, 0, width, height), 0)]
        if identifier == "tiff-classic-be-tile-u8-c3-lzw-p2":
            selections += [("odd", (7, 9, 65, 49), 0), ("edge", (width - 31, height - 27, 31, 27), 0), ("physical-boundary-crossing", (55, 51, 31, 29), 0)]
        if has_overview:
            selections.append(("overview", (0, 0, (width + 1) // 2, (height + 1) // 2), 1))
        oracle_records = []
        for kind, window, level in selections:
            oracle_path = output / "oracles" / f"{identifier}.{kind}.bip"
            payload = write_oracle(dataset, dtype, window, level, oracle_path)
            formula_values = overview_values(width, height, window[2], window[3], bands, dtype) if level else values(window[0], window[1], window[2], window[3], bands, dtype)
            source_payload = np.asarray(formula_values, dtype=DTYPES[dtype][2]).tobytes(order="C")
            formula = None
            if not lossy:
                formula = source_payload
                if payload != formula:
                    raise RuntimeError(f"GTiff oracle differs from first-party formula: {identifier}/{kind}")
            record = selection_record(kind, window, level, oracle_path, manifest_path, "GTiff", formula)
            if lossy:
                reference_path = output / "oracles" / f"{identifier}.{kind}.source.bip"
                reference_path.write_bytes(source_payload)
                decoded = np.frombuffer(payload, dtype=np.uint8).astype(np.float64)
                reference = np.frombuffer(source_payload, dtype=np.uint8).astype(np.float64)
                difference = np.abs(decoded - reference)
                max_absolute = float(difference.max())
                relative_full_scale = max_absolute / 255.0
                mse = float(np.mean(np.square(decoded - reference)))
                psnr = math.inf if mse == 0.0 else 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)
                if max_absolute > 16.0 or relative_full_scale > 0.063 or psnr < 35.0:
                    raise RuntimeError(f"lossy tolerance failed for {identifier}: max={max_absolute}, relative={relative_full_scale}, psnr={psnr}")
                record["comparison_reference"] = repository_record(reference_path, manifest_path)
                record["tolerance"] = {"kind": "lossy", "absolute": 16.0, "relative_full_scale": 0.063, "psnr_db_min": 35.0, "observed_max_absolute": max_absolute, "observed_relative_full_scale": relative_full_scale, "observed_psnr_db": psnr}
            oracle_records.append(record)
        metadata = exact_metadata(dataset)
        band = dataset.GetRasterBand(1)
        block_x, block_y = band.GetBlockSize()
        dataset = None
        fixtures.append({
            "id": f"f1.{identifier}",
            "artifact": repository_record(artifact, manifest_path),
            "generation": {"kind": "generation", "seed": SEED, "driver": "GTiff", "options": options, "inputs": [repository_record(ROOT / "scripts/generate_f1_corpus.py", manifest_path)], "command": ["python3", "scripts/generate_f1_corpus.py", "--compact"]},
            "structure": structure("geotiff", container, width, height, dtype, bands, endian, organization, planar, compression, predictor, 2 if has_overview else 1, (block_x, block_y)),
            "metadata_expectation": metadata,
            "oracle_selections": oracle_records,
            "expectation": expectation(classification=classification),
        })
    with tempfile.TemporaryDirectory(prefix="cugeo-raster-f1-jp2-") as temporary_name:
        temporary = pathlib.Path(temporary_name)
        for lane in COMPACT_JP2:
            identifier, width, height, dtype, bands, container, progression, reversible, lossy = lane
            source_path = temporary / f"{identifier}.source.tif"
            source = source_dataset(source_path, width, height, dtype, bands)
            suffix = ".jp2" if container == "jp2" else ".j2k"
            artifact = output / f"{identifier}{suffix}"
            options = make_jpeg2000(artifact, source, container, progression, reversible)
            source = None
            dataset = gdal.OpenEx(str(artifact), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
            selections = [("full", (0, 0, width, height), 0)]
            if identifier == "j2k-u8-c3-rlcp":
                selections += [("odd", (7, 9, 65, 49), 0), ("edge", (width - 31, height - 27, 31, 27), 0), ("physical-boundary-crossing", (55, 51, 31, 29), 0), ("resolution", (0, 0, (width + 1) // 2, (height + 1) // 2), 1)]
            oracle_records = []
            for kind, window, level in selections:
                oracle_path = output / "oracles" / f"{identifier}.{kind}.bip"
                payload = write_oracle(dataset, dtype, window, level, oracle_path)
                formula = None
                source_payload = np.asarray(values(window[0], window[1], window[2], window[3], bands, dtype), dtype=DTYPES[dtype][2]).tobytes(order="C")
                if reversible and level == 0:
                    formula = source_payload
                    if payload != formula:
                        raise RuntimeError(f"JP2OpenJPEG lossless oracle differs from first-party formula: {identifier}/{kind}")
                record = selection_record(kind, window, level, oracle_path, manifest_path, "JP2OpenJPEG", formula, "external-derived-resolution" if level else "seed-window")
                if lossy:
                    reference_path = output / "oracles" / f"{identifier}.{kind}.source.bip"
                    reference_path.write_bytes(source_payload)
                    decoded = np.frombuffer(payload, dtype=np.uint8).astype(np.float64)
                    reference = np.frombuffer(source_payload, dtype=np.uint8).astype(np.float64)
                    difference = np.abs(decoded - reference)
                    max_absolute = float(difference.max())
                    relative_full_scale = max_absolute / 255.0
                    mse = float(np.mean(np.square(decoded - reference)))
                    psnr = math.inf if mse == 0.0 else 20.0 * math.log10(255.0) - 10.0 * math.log10(mse)
                    if max_absolute > 16.0 or relative_full_scale > 0.063 or psnr < 35.0:
                        raise RuntimeError(f"lossy tolerance failed for {identifier}: max={max_absolute}, relative={relative_full_scale}, psnr={psnr}")
                    record["comparison_reference"] = repository_record(reference_path, manifest_path)
                    record["tolerance"] = {"kind": "lossy", "absolute": 16.0, "relative_full_scale": 0.063, "psnr_db_min": 35.0, "observed_max_absolute": max_absolute, "observed_relative_full_scale": relative_full_scale, "observed_psnr_db": psnr}
                oracle_records.append(record)
            metadata = exact_metadata(dataset)
            dataset = None
            fixtures.append({
                "id": f"f1.{identifier}",
                "artifact": repository_record(artifact, manifest_path),
                "generation": {"kind": "generation", "seed": SEED, "driver": "JP2OpenJPEG", "options": options, "inputs": [repository_record(ROOT / "scripts/generate_f1_corpus.py", manifest_path)], "command": ["python3", "scripts/generate_f1_corpus.py", "--compact"]},
                "structure": structure("jpeg2000", container, width, height, dtype, bands, "not-applicable", "codestream", "contiguous", "jpeg2000-reversible" if reversible else "jpeg2000-irreversible", "none", 5, (64, 64), progression=progression, code_block=(32, 32), wavelet_transform="reversible-5x3" if reversible else "irreversible-9x7", quality=100 if reversible else 80, geo_jp2=container == "jp2", gml_jp2=False),
                "metadata_expectation": metadata,
                "oracle_selections": oracle_records,
                "expectation": expectation(),
            })
    return fixtures


def patch_classic_short(data: bytes, tag_wanted: int, replacement: int) -> bytes:
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        raise RuntimeError("mutation seed is not classic TIFF")
    ifd = struct.unpack_from(endian + "I", data, 4)[0]
    count = struct.unpack_from(endian + "H", data, ifd)[0]
    output = bytearray(data)
    for index in range(count):
        entry = ifd + 2 + index * 12
        tag, field_type, value_count = struct.unpack_from(endian + "HHI", data, entry)
        if tag == tag_wanted and field_type == 3 and value_count == 1:
            struct.pack_into(endian + "H", output, entry + 8, replacement)
            return bytes(output)
    raise RuntimeError(f"TIFF tag {tag_wanted} not found")


def patch_classic_long(data: bytes, tag_wanted: int, replacement: int) -> bytes:
    endian = "<" if data[:2] == b"II" else ">"
    if struct.unpack_from(endian + "H", data, 2)[0] != 42:
        raise RuntimeError("mutation seed is not classic TIFF")
    ifd = struct.unpack_from(endian + "I", data, 4)[0]
    count = struct.unpack_from(endian + "H", data, ifd)[0]
    output = bytearray(data)
    for index in range(count):
        entry = ifd + 2 + index * 12
        tag, field_type, value_count = struct.unpack_from(endian + "HHI", data, entry)
        if tag == tag_wanted and field_type == 4 and value_count == 1:
            struct.pack_into(endian + "I", output, entry + 8, replacement)
            return bytes(output)
    raise RuntimeError(f"TIFF tag {tag_wanted} not found")


def mutate_j2k_component(data: bytes, component: int, field: str, replacement: int) -> bytes:
    siz = data.find(b"\xff\x51")
    if siz < 0:
        raise RuntimeError("JPEG2000 mutation seed has no SIZ marker")
    component_table = siz + 40
    offset = component_table + component * 3 + {"precision": 0, "xrsiz": 1, "yrsiz": 2}[field]
    output = bytearray(data)
    output[offset] = replacement
    return bytes(output)


def mutation_contract(source: bytes, result: bytes) -> dict[str, Any]:
    """Record exact reviewed byte edits; the offline checker reconstructs them."""
    return {
        "source_bytes": len(source),
        "result_bytes": len(result),
        "truncate_to": len(result) if len(result) < len(source) else None,
        "byte_edits": [
            {"offset": offset, "before": before, "after": after}
            for offset, (before, after) in enumerate(zip(source, result))
            if before != after
        ],
    }


def compact_negative_records(output: pathlib.Path, manifest_path: pathlib.Path, positives: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_id = {item["id"]: item for item in positives}
    tiff_seed_record = by_id["f1.tiff-classic-le-strip-u8-c1-none"]
    tiff_seed = (manifest_path.parent / tiff_seed_record["artifact"]["path"]).read_bytes()
    jp2_seed_record = by_id["f1.jp2-u8-c1-lrcp"]
    jp2_seed = (manifest_path.parent / jp2_seed_record["artifact"]["path"]).read_bytes()
    j2k_seed_record = by_id["f1.j2k-u8-c3-rlcp"]
    j2k_seed = (manifest_path.parent / j2k_seed_record["artifact"]["path"]).read_bytes()
    mutations = (
        ("tiff-truncated", ".tif", tiff_seed[: max(16, len(tiff_seed) // 3)], tiff_seed_record, "parse", "truncated-input", "truncated TIFF", "truncation"),
        ("tiff-corrupt-byte-count", ".tif", patch_classic_long(tiff_seed, 279, 0x7FFFFFFF), tiff_seed_record, "parse", "corrupt-byte-count", "TIFF byte count exceeds file", "tag-patch"),
        ("tiff-unsupported-compression", ".tif", patch_classic_short(tiff_seed, 259, 65000), tiff_seed_record, "plan", "unsupported-compression", "unsupported TIFF compression", "tag-patch"),
        ("jp2-malformed-box", ".jp2", b"\x00\x00\x00\x01" + jp2_seed[4:], jp2_seed_record, "parse", "malformed-container", "malformed JP2 box", "box-length-patch"),
        ("jp2-truncated-codestream", ".jp2", jp2_seed[: max(16, len(jp2_seed) // 3)], jp2_seed_record, "parse", "truncated-input", "truncated JPEG2000 codestream", "truncation"),
        ("j2k-unsupported-signed-component", ".j2k", mutate_j2k_component(j2k_seed, 0, "precision", 0x87), j2k_seed_record, "parse", "unsupported-sample", "signed JPEG2000 component", "siz-component-patch"),
        ("j2k-unsupported-mixed-precision", ".j2k", mutate_j2k_component(j2k_seed, 1, "precision", 11), j2k_seed_record, "parse", "unsupported-component-precision", "mixed JPEG2000 component precision", "siz-component-patch"),
        ("j2k-unsupported-mixed-dimensions", ".j2k", mutate_j2k_component(j2k_seed, 1, "xrsiz", 2), j2k_seed_record, "parse", "unsupported-component-shape", "mixed JPEG2000 component dimensions", "siz-component-patch"),
        ("j2k-unsupported-subsampled-component", ".j2k", mutate_j2k_component(mutate_j2k_component(j2k_seed, 1, "xrsiz", 2), 1, "yrsiz", 2), j2k_seed_record, "parse", "unsupported-component-subsampling", "subsampled JPEG2000 component", "siz-component-subsampling-patch"),
    )
    records = []
    for identifier, suffix, payload, seed_record, phase, category, message, mutation in mutations:
        artifact = output / f"{identifier}{suffix}"
        artifact.write_bytes(payload)
        seed_structure = copy.deepcopy(seed_record["structure"])
        if identifier == "j2k-unsupported-signed-component":
            seed_structure["component_structure"][0]["signed"] = True
        elif identifier == "j2k-unsupported-mixed-precision":
            seed_structure["component_structure"][1]["bits"] = 12
        elif identifier == "j2k-unsupported-mixed-dimensions":
            seed_structure["component_structure"][1]["x_sampling"] = 2
        elif identifier == "j2k-unsupported-subsampled-component":
            seed_structure["component_structure"][1]["x_sampling"] = 2
            seed_structure["component_structure"][1]["y_sampling"] = 2
        records.append({
            "id": f"f1.{identifier}",
            "artifact": repository_record(artifact, manifest_path),
            "generation": {"kind": "mutation", "seed": SEED, "driver": seed_record["generation"]["driver"], "options": {"mutation": mutation, "source_id": seed_record["id"], "source_sha256": seed_record["artifact"]["sha256"], **mutation_contract((manifest_path.parent / seed_record["artifact"]["path"]).read_bytes(), payload)}, "inputs": [seed_record["artifact"]], "command": ["python3", "scripts/generate_f1_corpus.py", "--compact"]},
            "structure": seed_structure,
            "metadata_expectation": seed_record["metadata_expectation"],
            "oracle_selections": [],
            "expectation": expectation("failure", phase, "must-remain-unchanged", category, message),
        })
    # Selection failures deliberately reference valid bytes.  The incompatibility
    # is knowable at plan time and must not mutate a destination.
    for identifier, seed_id, category, message in (
        ("tiff-out-of-bounds-request", "f1.tiff-classic-le-strip-u8-c1-none", "invalid-window", "TIFF window outside image"),
        ("jp2-out-of-bounds-request", "f1.jp2-u8-c1-lrcp", "invalid-window", "JPEG2000 window outside image"),
    ):
        seed_record = by_id[seed_id]
        records.append({
            "id": f"f1.{identifier}",
            "artifact": seed_record["artifact"],
            "generation": {"kind": "identity", "seed": SEED, "driver": seed_record["generation"]["driver"], "options": {"selection": [seed_record["structure"]["width"] - 1, seed_record["structure"]["height"] - 1, 2, 2], "source_id": seed_record["id"], "source_sha256": seed_record["artifact"]["sha256"]}, "inputs": [seed_record["artifact"]], "command": ["python3", "scripts/generate_f1_corpus.py", "--compact"]},
            "structure": seed_record["structure"],
            "metadata_expectation": seed_record["metadata_expectation"],
            "oracle_selections": [],
            "expectation": expectation("failure", "plan", "must-remain-unchanged", category, message),
        })
    return records


def generate_compact(tools: dict[str, Any]) -> None:
    output = COMPACT_OUTPUT
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "SOURCE_MANIFEST.json"
    # Generated targets are enumerated; documentation/schema files are untouched.
    for path in output.glob("*.tif"):
        path.unlink()
    for path in output.glob("*.jp2"):
        path.unlink()
    for path in output.glob("*.j2k"):
        path.unlink()
    shutil.rmtree(output / "oracles", ignore_errors=True)
    positives = compact_positive_records(output, manifest_path)
    negatives = compact_negative_records(output, manifest_path, positives)
    manifest = shared_manifest_fields(manifest_path, tools, "compact")
    manifest["fixtures"] = positives + negatives
    manifest["scalable_lanes"] = []
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}: {len(manifest['fixtures'])} cases")


def scalable_windows(size: int) -> list[tuple[str, tuple[int, int, int, int]]]:
    return [
        ("center-32", ((size - 32) // 2, (size - 32) // 2, 32, 32)),
        ("edge-48", (size - 48, size - 48, 48, 48)),
        ("odd-33x47", ((size - 33) // 2, (size - 47) // 2, 33, 47)),
    ]


def generate_scalable(tools: dict[str, Any]) -> None:
    SCALABLE_OUTPUT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(SCALABLE_ORACLES, ignore_errors=True)
    SCALABLE_ORACLES.mkdir(parents=True, exist_ok=True)
    manifest_path = SCALABLE_MANIFEST
    lanes = []
    with tempfile.TemporaryDirectory(prefix="cugeo-raster-f1-scalable-") as temporary_name:
        temporary = pathlib.Path(temporary_name)
        for lane in SCALABLE_LANES:
            identifier, family, size, dtype, bands, organization, endian, compression, predictor, scale_class = lane
            if family == "tiff":
                artifact = SCALABLE_OUTPUT / f"{identifier}.tif"
                container = "bigtiff" if "bigtiff" in identifier else "classic-tiff"
                options = make_tiff(artifact, size, size, dtype, bands, container, endian, organization, "contiguous", compression, predictor, False)
                driver = "GTiff"
                dataset = gdal.OpenEx(str(artifact), gdal.OF_RASTER, allowed_drivers=[driver])
                format_family = "geotiff"
                # For a chunky multi-band strip, GDAL reports per-band access
                # blocks rather than the physical RowsPerStrip tag. F1 records
                # the physical container geometry.
                block = (size, size) if organization == "strip" else dataset.GetRasterBand(1).GetBlockSize()
                structure_record = structure(format_family, container, size, size, dtype, bands, endian, organization, "contiguous", compression, predictor, 1, tuple(block))
            else:
                source_path = temporary / f"{identifier}.source.tif"
                source = source_dataset(source_path, size, size, dtype, bands)
                artifact = SCALABLE_OUTPUT / f"{identifier}.{family}"
                options = make_jpeg2000(artifact, source, family, "RPCL", True)
                source = None
                driver = "JP2OpenJPEG"
                dataset = gdal.OpenEx(str(artifact), gdal.OF_RASTER, allowed_drivers=[driver])
                format_family = "jpeg2000"
                structure_record = structure(format_family, family, size, size, dtype, bands, "not-applicable", "codestream", "contiguous", "jpeg2000-reversible", "none", 5, (512, 512), progression="RPCL", code_block=(32, 32), wavelet_transform="reversible-5x3", quality=100, geo_jp2=family == "jp2", gml_jp2=False)
            selections = []
            for kind, window in scalable_windows(size):
                oracle_path = SCALABLE_ORACLES / f"{identifier}.{kind}.bip"
                payload = write_oracle(dataset, dtype, window, 0, oracle_path)
                formula = np.asarray(values(window[0], window[1], window[2], window[3], bands, dtype), dtype=DTYPES[dtype][2]).tobytes(order="C")
                if payload != formula:
                    raise RuntimeError(f"scalable oracle differs from formula: {identifier}/{kind}")
                selections.append(selection_record(kind, window, 0, oracle_path, manifest_path, driver, formula))
            metadata = exact_metadata(dataset)
            dataset = None
            lanes.append({
                "id": f"f1.{identifier}",
                "scale_class": scale_class,
                "product_native_equivalent": family in {"jp2", "j2k"} and scale_class == "large" and size == 4096,
                "artifact": {"ignored_path": relative(artifact, ROOT), "sha256": digest(artifact), "bytes": artifact.stat().st_size},
                "generation": {"kind": "generation", "seed": SEED, "driver": driver, "options": options, "inputs": [repository_record(ROOT / "scripts/generate_f1_corpus.py", manifest_path)], "command": ["python3", "scripts/generate_f1_corpus.py", "--scalable"], "runtime_dependency": False},
                "structure": structure_record,
                "metadata_expectation": metadata,
                "oracle_selections": selections,
            })
            print(f"generated {identifier}: {artifact.stat().st_size} bytes", flush=True)
    manifest = shared_manifest_fields(manifest_path, tools, "scalable")
    manifest["fixtures"] = []
    manifest["scalable_lanes"] = lanes
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}: {len(lanes)} scalable lanes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compact", action="store_true")
    parser.add_argument("--scalable", action="store_true")
    args = parser.parse_args()
    if not args.compact and not args.scalable:
        parser.error("select --compact and/or --scalable")
    tools = require_tools()
    if args.compact:
        generate_compact(tools)
    if args.scalable:
        generate_scalable(tools)


if __name__ == "__main__":
    main()
