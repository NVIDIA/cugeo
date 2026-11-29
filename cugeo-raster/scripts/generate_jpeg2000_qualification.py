#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate and verify the small JPEG2000 JP0 qualification corpus.

GDAL's explicitly selected JP2OpenJPEG driver is an offline fixture/oracle
tool.  It is not used by cugeo-raster at runtime.  Large scale fixtures are
deliberately outside this script and outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

try:
    from scripts.jpeg2000_evidence_identity import (
        frozen_producer_revision,
    )
except ModuleNotFoundError:
    from jpeg2000_evidence_identity import (  # type: ignore[no-redef]
        frozen_producer_revision,
    )


ROOT = Path(__file__).resolve().parents[1]
CHECKED_IN = ROOT / "tests" / "data" / "jpeg2000"
CANONICAL_MANIFEST = CHECKED_IN / "SOURCE_MANIFEST.json"
GENERATOR_VERSION = "1.2.1"
GDAL_VERSION = "3.8.4"
GDAL_VERSION_LABEL = f"GDAL {GDAL_VERSION}"
JP2OPENJPEG_DRIVER = "JP2OpenJPEG"
LIBRARY_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip()
JP0_IDS = {
    "jpeg2000.jp0-raw-u8-c4-tiled-rpcl",
    "jpeg2000.jp0-raw-u8-c4-tiled-rpcl-resolution-discard1",
    "jpeg2000.jp0-unsupported-signed-i16-c1",
    "jpeg2000.jp0-unsupported-subsampled-ycbcr420-c3",
    "jpeg2000.jp0-corrupt-siz-length",
    "jpeg2000.jp0-truncated-codestream",
    "jpeg2000.jp0-unsupported-mixed-precision-c4",
    "jpeg2000.jp0-unsupported-mixed-dimensions-c4",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def deterministic_bytes(width: int, height: int, band: int) -> bytes:
    return bytes(
        ((x * (11 + band * 2) + y * (17 + band * 3) + band * 41 + (x * y) % 29) & 0xFF)
        for y in range(height)
        for x in range(width)
    )


def require_jp2openjpeg():
    os.environ["GDAL_PAM_ENABLED"] = "NO"
    try:
        from osgeo import gdal
    except ImportError as error:
        raise SystemExit("generation requires Python osgeo.gdal") from error
    gdal.UseExceptions()
    observed_version = gdal.VersionInfo("RELEASE_NAME")
    if observed_version != GDAL_VERSION:
        raise SystemExit(
            f"generation requires GDAL {GDAL_VERSION}, found {observed_version}"
        )
    driver = gdal.GetDriverByName(JP2OPENJPEG_DRIVER)
    if driver is None:
        raise SystemExit("generation requires the GDAL JP2OpenJPEG driver")
    return gdal, driver


def create_mem(gdal, width: int, height: int, bands: int, dtype: int):
    dataset = gdal.GetDriverByName("MEM").Create("", width, height, bands, dtype)
    if dataset is None:
        raise RuntimeError("create in-memory source")
    for band_index in range(1, bands + 1):
        if dtype == gdal.GDT_Byte:
            payload = deterministic_bytes(width, height, band_index - 1)
        elif dtype == gdal.GDT_Int16:
            values = (
                ((x * 31 - y * 19 + ((x * y) % 97)) % 4096) - 2048
                for y in range(height)
                for x in range(width)
            )
            payload = b"".join(struct.pack("<h", value) for value in values)
        else:
            raise AssertionError(dtype)
        dataset.GetRasterBand(band_index).WriteRaster(0, 0, width, height, payload)
    return dataset


def bip_bytes(dataset, gdal, dtype: int) -> bytes:
    sample_bytes = gdal.GetDataTypeSize(dtype) // 8
    bands = dataset.RasterCount
    return dataset.ReadRaster(
        0,
        0,
        dataset.RasterXSize,
        dataset.RasterYSize,
        buf_type=dtype,
        band_list=list(range(1, bands + 1)),
        buf_pixel_space=bands * sample_bytes,
        buf_line_space=dataset.RasterXSize * bands * sample_bytes,
        buf_band_space=sample_bytes,
    )


def overview_bip_bytes(dataset, overview_index: int) -> tuple[int, int, bytes]:
    overviews = [
        dataset.GetRasterBand(band).GetOverview(overview_index)
        for band in range(1, dataset.RasterCount + 1)
    ]
    if any(overview is None for overview in overviews):
        raise RuntimeError(f"missing codestream resolution {overview_index}")
    width = overviews[0].XSize
    height = overviews[0].YSize
    if any(overview.XSize != width or overview.YSize != height for overview in overviews):
        raise RuntimeError("codestream resolution component shapes disagree")
    planes = [overview.ReadRaster() for overview in overviews]
    return width, height, bytes(
        planes[band][pixel]
        for pixel in range(width * height)
        for band in range(len(planes))
    )


def create_copy(driver, path: Path, source, options: list[str]) -> None:
    output = driver.CreateCopy(str(path), source, strict=1, options=options)
    if output is None:
        raise RuntimeError(f"JP2OpenJPEG failed to create {path.name}")
    output.FlushCache()
    output = None


def mutate_raw(base: bytes, name: str) -> bytes:
    siz = base.find(b"\xff\x51")
    if siz < 0:
        raise RuntimeError("raw C4 seed has no SIZ marker")
    component_table = siz + 40
    if name == "mixed_precision":
        output = bytearray(base)
        output[component_table + 3] = 11  # component 1: unsigned 12-bit
        return bytes(output)
    if name == "mixed_dimensions":
        output = bytearray(base)
        output[component_table + 4] = 2  # component 1: XRsiz=2
        return bytes(output)
    raise AssertionError(name)


def generate(output: Path) -> tuple[list[dict[str, object]], str]:
    gdal, driver = require_jp2openjpeg()
    output.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    width, height, components = 130, 98, 4
    c4_source = create_mem(gdal, width, height, components, gdal.GDT_Byte)
    c4_path = output / "raw_u8_c4_tiled.j2k"
    common = [
        "CODEC=J2K",
        "REVERSIBLE=YES",
        "QUALITY=100",
        "RESOLUTIONS=5",
        "BLOCKXSIZE=64",
        "BLOCKYSIZE=48",
        "CODEBLOCK_WIDTH=16",
        "CODEBLOCK_HEIGHT=16",
        "PROGRESSION=RPCL",
        "YCC=NO",
        "GeoJP2=NO",
        "GMLJP2=NO",
    ]
    create_copy(driver, c4_path, c4_source, common)
    reopened = gdal.OpenEx(str(c4_path), gdal.OF_RASTER, allowed_drivers=["JP2OpenJPEG"])
    oracle_path = output / "raw_u8_c4_tiled.oracle.bip"
    oracle_path.write_bytes(bip_bytes(reopened, gdal, gdal.GDT_Byte))
    reduced_width, reduced_height, reduced = overview_bip_bytes(reopened, 0)
    reduced_oracle_path = output / "raw_u8_c4_tiled.resolution_discard1.oracle.bip"
    reduced_oracle_path.write_bytes(reduced)
    reopened = None
    records.append(
        {
            "id": "raw-u8-c4-tiled-rpcl",
            "classification": "candidate-lossless",
            "path": c4_path.name,
            "oracle_path": oracle_path.name,
            "container": "j2k",
            "width": width,
            "height": height,
            "components": components,
            "precision": 8,
            "dtype": "uint8",
            "tiles": [3, 3],
            "tile_size": [64, 48],
            "code_block": [16, 16],
            "resolutions": 5,
            "progression": "RPCL",
            "generation_options": common,
            "required_windows": {
                "odd": [7, 9, 65, 49],
                "tile_and_code_block_crossing": [55, 39, 31, 27],
                "edge": [113, 81, 17, 17],
            },
            "resolution_oracles": [
                {
                    "discard_levels": 1,
                    "width": reduced_width,
                    "height": reduced_height,
                    "path": reduced_oracle_path.name,
                    "selection": "JP2OpenJPEG codestream overview 0",
                }
            ],
        }
    )

    signed_source = create_mem(gdal, 47, 35, 1, gdal.GDT_Int16)
    signed_path = output / "unsupported_signed_i16_c1.j2k"
    create_copy(
        driver,
        signed_path,
        signed_source,
        ["CODEC=J2K", "REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=3"],
    )
    records.append(
        {
            "id": "unsupported-signed-i16-c1",
            "classification": "reject-unsupported",
            "path": signed_path.name,
            "container": "j2k",
            "width": 47,
            "height": 35,
            "components": 1,
            "precision": 16,
            "signed": True,
            "valid_complete_codestream": True,
            "generation_options": [
                "CODEC=J2K",
                "REVERSIBLE=YES",
                "QUALITY=100",
                "RESOLUTIONS=3",
            ],
            "expected_phase": "native-inspection",
            "expected_error_contains": "signed JPEG2000 components are unsupported",
            "destination_mutation": "none-before-enqueue",
        }
    )

    rgb_source = create_mem(gdal, 128, 96, 3, gdal.GDT_Byte)
    for index, interpretation in enumerate((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand), 1):
        rgb_source.GetRasterBand(index).SetColorInterpretation(interpretation)
    subsampled_path = output / "unsupported_subsampled_ycbcr420_c3.j2k"
    create_copy(
        driver,
        subsampled_path,
        rgb_source,
        [
            "CODEC=J2K",
            "REVERSIBLE=NO",
            "QUALITY=100",
            "RESOLUTIONS=4",
            "YCBCR420=YES",
        ],
    )
    records.append(
        {
            "id": "unsupported-subsampled-ycbcr420-c3",
            "classification": "reject-unsupported",
            "path": subsampled_path.name,
            "container": "j2k",
            "width": 128,
            "height": 96,
            "components": 3,
            "precision": 8,
            "signed": False,
            "component_sampling": [[1, 1], [2, 2], [2, 2]],
            "valid_complete_codestream": True,
            "generation_options": [
                "CODEC=J2K",
                "REVERSIBLE=NO",
                "QUALITY=100",
                "RESOLUTIONS=4",
                "YCBCR420=YES",
            ],
            "expected_phase": "native-inspection",
            "expected_error_contains": "subsampled JPEG2000 components are unsupported",
            "destination_mutation": "none-before-enqueue",
        }
    )

    base = c4_path.read_bytes()
    mutations = {
        "corrupt_siz_length.j2k": (base[:4] + b"\xff\xff" + base[6:], "native-inspection", "SIZ marker exceeds codestream", "replace SIZ Lsiz at bytes 4..6 with 0xffff"),
        # Preserve the complete SIZ marker so native bounded inspection can
        # classify the shape, then cut inside the following coding metadata.
        "truncated_codestream.j2k": (base[:60], "codec-parse", "codec must reject before enqueue", "retain bytes 0..60, including the complete SIZ marker"),
        "unsupported_mixed_precision_c4.j2k": (mutate_raw(base, "mixed_precision"), "native-inspection", "different type/precision", "set component 1 Ssiz to unsigned 12-bit at byte 45"),
        "unsupported_mixed_dimensions_c4.j2k": (mutate_raw(base, "mixed_dimensions"), "native-inspection", "subsampled JPEG2000 components are unsupported", "set component 1 XRsiz to 2 at byte 46"),
    }
    for filename, (payload, phase, expected, mutation) in mutations.items():
        path = output / filename
        path.write_bytes(payload)
        records.append(
            {
                "id": filename.removesuffix(".j2k").replace("_", "-"),
                "classification": "reject-corrupt" if filename.startswith(("corrupt", "truncated")) else "reject-unsupported",
                "path": filename,
                "mutation_seed": c4_path.name,
                "mutation": mutation,
                "expected_phase": phase,
                "expected_error_contains": expected,
                "destination_mutation": "none-before-enqueue",
                "valid_complete_codestream": not filename.startswith(("corrupt", "truncated", "unsupported_mixed")),
            }
        )

    for record in records:
        path = output / str(record["path"])
        record["bytes"] = path.stat().st_size
        record["sha256"] = sha256(path)
        if "oracle_path" in record:
            oracle = output / str(record["oracle_path"])
            record["oracle_bytes"] = oracle.stat().st_size
            record["oracle_sha256"] = sha256(oracle)
        for resolution in record.get("resolution_oracles", []):
            resolution_path = output / str(resolution["path"])
            resolution["bytes"] = resolution_path.stat().st_size
            resolution["sha256"] = sha256(resolution_path)
    return records, gdal.VersionInfo("RELEASE_NAME")


def verify_generated(directory: Path, records: list[dict[str, object]]) -> None:
    for fixture in records:
        path = directory / str(fixture["path"])
        if path.stat().st_size != fixture["bytes"] or sha256(path) != fixture["sha256"]:
            raise SystemExit(f"generated JP0 fixture identity mismatch: {path}")
        if "oracle_path" in fixture:
            oracle = directory / str(fixture["oracle_path"])
            if oracle.stat().st_size != fixture["oracle_bytes"] or sha256(oracle) != fixture["oracle_sha256"]:
                raise SystemExit(f"generated JP0 oracle identity mismatch: {oracle}")
            sample_bytes = 1 if fixture["precision"] <= 8 else 2
            expected = fixture["width"] * fixture["height"] * fixture["components"] * sample_bytes
            if oracle.stat().st_size != expected:
                raise SystemExit(f"generated JP0 oracle extent mismatch: {oracle}")
        for resolution in fixture.get("resolution_oracles", []):
            oracle = directory / str(resolution["path"])
            if oracle.stat().st_size != resolution["bytes"] or sha256(oracle) != resolution["sha256"]:
                raise SystemExit(f"generated JP0 resolution oracle identity mismatch: {oracle}")
            expected = resolution["width"] * resolution["height"] * fixture["components"]
            if oracle.stat().st_size != expected:
                raise SystemExit(f"generated JP0 resolution oracle extent mismatch: {oracle}")


def file_record(path: str, digest: str, media_type: str) -> dict[str, object]:
    return {"path": path, "sha256": digest, "media_type": media_type}


def first_party_source(
    source_id: str, path: str, digest: str, media_type: str, description: str
) -> dict[str, object]:
    return {
        "id": source_id,
        "file": file_record(path, digest, media_type),
        "provenance": {
            "kind": "first-party",
            "origin": "cuRaster repository",
            "revision": f"jpeg2000-jp0-generator-{GENERATOR_VERSION}",
            "retrieved_on": "2026-09-16",
            "description": description,
        },
        "license": {
            "name": "Apache License 2.0",
            "url": "https://www.apache.org/licenses/LICENSE-2.0",
            "record": file_record("../../../LICENSE", sha256(ROOT / "LICENSE"), "text/plain"),
            "redistribution": "allowed",
            "required_notice": None,
        },
    }


def structure(
    *,
    width: int,
    height: int,
    components: int,
    dtype: str,
    sample_bits: int,
    levels: int,
    block: tuple[int, int] | None,
    compression: str,
    metadata: dict[str, object],
) -> dict[str, object]:
    return {
        "format_family": "jpeg2000",
        "container": "j2k",
        "width": width,
        "height": height,
        "components": components,
        "dtype": dtype,
        "sample_bits": sample_bits,
        "byte_order": "not-applicable",
        "interleave": "pixel",
        "organization": "codestream",
        "block": None if block is None else {"kind": "codestream-tile", "width": block[0], "height": block[1]},
        "compression": compression,
        "predictor": "none",
        "levels": levels,
        "source_window": None,
        "metadata": metadata,
    }


def oracle_producer_revision(owner: str) -> dict[str, object]:
    return frozen_producer_revision(owner, LIBRARY_VERSION)


def canonical_fixtures(
    generated: list[dict[str, object]], gdal_version: str
) -> list[dict[str, object]]:
    if gdal_version != GDAL_VERSION:
        raise RuntimeError(
            f"canonical generation requires GDAL {GDAL_VERSION}, found {gdal_version}"
        )
    by_id = {str(record["id"]): record for record in generated}
    generator_path = "../../../scripts/generate_jpeg2000_qualification.py"
    generator_hash = sha256(ROOT / "scripts" / "generate_jpeg2000_qualification.py")
    generator_file = file_record(generator_path, generator_hash, "text/x-python")
    generated_source = first_party_source(
        "curaster-jpeg2000-jp0-closed-form-source",
        generator_path,
        generator_hash,
        "text/x-python",
        "Closed-form integer raster samples generated without random input.",
    )
    c4 = by_id["raw-u8-c4-tiled-rpcl"]
    c4_artifact = file_record(str(c4["path"]), str(c4["sha256"]), "image/j2k")
    c4_source = first_party_source(
        "curaster-jpeg2000-jp0-c4-seed",
        str(c4["path"]),
        str(c4["sha256"]),
        "image/j2k",
        "Deterministic lossless C4 codestream generated by the first-party JP0 generator.",
    )

    def recipe(
        *,
        kind: str,
        identifier: str,
        options: dict[str, object],
        inputs: list[dict[str, object]],
        gdal_tool: bool,
    ) -> dict[str, object]:
        tool = (
            {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL}
            if gdal_tool
            else {
                "name": "generate_jpeg2000_qualification.py",
                "version": GENERATOR_VERSION,
            }
        )
        return {
            "kind": kind,
            "id": identifier,
            "version": GENERATOR_VERSION,
            "seed": 0,
            "tool": tool,
            "command": ["python3", "scripts/generate_jpeg2000_qualification.py", "--update-checked-in"],
            "options": options,
            "inputs": inputs,
        }

    def oracle(
        *, pixels: dict[str, object] | None, expected_error: dict[str, object] | None,
        options: dict[str, object], owner: str = "external"
    ) -> dict[str, object]:
        identities = {
            "external": ("GDAL JP2OpenJPEG", GDAL_VERSION_LABEL, JP2OPENJPEG_DRIVER),
            "native": (
                "cuRaster native JPEG2000 inspection",
                f"cuRaster {LIBRARY_VERSION}",
                "cuRaster-native-jpeg2000-inspector",
            ),
            "candidate": (
                "cuRaster private JPEG2000 candidate probe",
                f"cuRaster {LIBRARY_VERSION}",
                "cuRaster-private-jpeg2000-candidate-probe",
            ),
        }
        producer, version, driver = identities[owner]
        identified_options = dict(options)
        if owner in {"native", "candidate"}:
            identified_options["producer_revision"] = oracle_producer_revision(owner)
        return {
            "producer": {"name": producer, "version": version},
            "driver": {"required": driver, "observed": driver},
            "options": identified_options,
            "pixels": pixels,
            "status": None,
            "expected_error": expected_error,
        }

    base_structure = structure(
        width=130,
        height=98,
        components=4,
        dtype="uint8",
        sample_bits=8,
        levels=5,
        block=(64, 48),
        compression="jpeg2000-reversible",
        metadata={
            "authority": "none",
            "progression": "RPCL",
            "code_block": [16, 16],
            "tiles": [3, 3],
            "component_sampling": [[1, 1], [1, 1], [1, 1], [1, 1]],
        },
    )
    gdal_codestream_identity = {
        "name": "GDAL",
        "version": GDAL_VERSION,
        "driver": JP2OPENJPEG_DRIVER,
    }
    generation_options = {
        "gdal_codestream_identity": gdal_codestream_identity,
        "closed_form_seed": "x/y/band integer formula; no PRNG",
        "creation_options": c4["generation_options"],
        "required_windows": c4["required_windows"],
    }
    fixtures: list[dict[str, object]] = [
        {
            "id": "jpeg2000.jp0-raw-u8-c4-tiled-rpcl",
            "artifact": c4_artifact,
            "source": generated_source,
            "recipe": recipe(kind="generation", identifier="jp0-c4-tiled-rpcl-v1", options=generation_options, inputs=[generator_file], gdal_tool=True),
            "structure": base_structure,
            "oracle": oracle(
                pixels=file_record(str(c4["oracle_path"]), str(c4["oracle_sha256"]), "application/octet-stream"),
                expected_error=None,
                options={"layout": "tightly-packed-bip", "color_conversion": "none", "selection": "full-resolution"},
            ),
            "expectation": {"support_classification": "qualified-candidate", "outcome": "success", "failure_phase": None, "destination_mutation": "expected-output"},
        }
    ]
    reduced = c4["resolution_oracles"][0]
    fixtures.append(
        {
            "id": "jpeg2000.jp0-raw-u8-c4-tiled-rpcl-resolution-discard1",
            "artifact": c4_artifact,
            "source": generated_source,
            "recipe": recipe(
                kind="generation",
                identifier="jp0-c4-resolution-oracle-v1",
                options={**generation_options, "resolution_discard_levels": 1, "output_shape": [reduced["width"], reduced["height"]]},
                inputs=[generator_file, c4_artifact],
                gdal_tool=True,
            ),
            "structure": {**base_structure, "metadata": {**base_structure["metadata"], "selection": {"kind": "codestream-resolution", "discard_levels": 1, "output_shape": [reduced["width"], reduced["height"]]}},},
            "oracle": oracle(
                pixels=file_record(str(reduced["path"]), str(reduced["sha256"]), "application/octet-stream"),
                expected_error=None,
                options={"layout": "tightly-packed-bip", "color_conversion": "none", "selection": str(reduced["selection"]), "output_shape": [reduced["width"], reduced["height"]]},
            ),
            "expectation": {"support_classification": "qualified-candidate", "outcome": "success", "failure_phase": None, "destination_mutation": "expected-output"},
        }
    )

    negative_specs = [
        ("unsupported-signed-i16-c1", "jpeg2000.jp0-unsupported-signed-i16-c1", generated_source, "generation", "unsupported-signed", 47, 35, 1, "int16", 16, 3, (47, 35), "jpeg2000-reversible", "unsupported-sample", "signed JPEG2000 components are unsupported"),
        ("unsupported-subsampled-ycbcr420-c3", "jpeg2000.jp0-unsupported-subsampled-ycbcr420-c3", generated_source, "generation", "unsupported-subsampled", 128, 96, 3, "uint8", 8, 4, (128, 96), "jpeg2000-irreversible", "unsupported-component-shape", "subsampled JPEG2000 components are unsupported"),
        ("corrupt-siz-length", "jpeg2000.jp0-corrupt-siz-length", c4_source, "mutation", "corrupt-siz", 130, 98, 4, "uint8", 8, 5, (64, 48), "jpeg2000-reversible", "invalid-codestream", "SIZ marker exceeds codestream"),
        ("truncated-codestream", "jpeg2000.jp0-truncated-codestream", c4_source, "mutation", "truncated-codestream", 130, 98, 4, "uint8", 8, 5, (64, 48), "jpeg2000-reversible", "truncated-codestream", "JPEG2000"),
        ("unsupported-mixed-precision-c4", "jpeg2000.jp0-unsupported-mixed-precision-c4", c4_source, "mutation", "mixed-precision", 130, 98, 4, "mixed-uint8-uint12", 12, 5, (64, 48), "jpeg2000-reversible", "unsupported-sample", "different type/precision"),
        ("unsupported-mixed-dimensions-c4", "jpeg2000.jp0-unsupported-mixed-dimensions-c4", c4_source, "mutation", "mixed-dimensions", 130, 98, 4, "uint8-subsampled", 8, 5, (64, 48), "jpeg2000-reversible", "unsupported-component-shape", "subsampled JPEG2000 components are unsupported"),
    ]
    for local_id, identifier, source, kind, recipe_id, width, height, components, dtype, bits, levels, block, compression, category, message in negative_specs:
        record = by_id[local_id]
        options = {
            "gdal_codestream_identity": gdal_codestream_identity,
            "generation_options": record.get("generation_options"),
            "mutation": record.get("mutation"),
            "valid_complete_codestream": record.get("valid_complete_codestream"),
            "expected_error_contains": message,
            "expected_failure_phase": "parse",
            "destination_mutation": "must-remain-unchanged",
        }
        if local_id == "unsupported-subsampled-ycbcr420-c3":
            options["known_investigation_gap"] = {
                "backend": "retained-nvimagecodec-nvjpeg2k",
                "observed": "accepted-without-unchanged-component-proof",
                "promotion_eligible": False,
            }
        metadata: dict[str, object] = {"authority": "none"}
        if "component_sampling" in record:
            metadata["component_sampling"] = record["component_sampling"]
        fixtures.append(
            {
                "id": identifier,
                "artifact": file_record(str(record["path"]), str(record["sha256"]), "image/j2k"),
                "source": source,
                "recipe": recipe(
                    kind=kind,
                    identifier=f"jp0-{recipe_id}-v1",
                    options=options,
                    inputs=[generator_file] if kind == "generation" else [c4_artifact],
                    gdal_tool=kind == "generation",
                ),
                "structure": structure(width=width, height=height, components=components, dtype=dtype, sample_bits=bits, levels=levels, block=block, compression=compression, metadata=metadata),
                "oracle": oracle(
                    pixels=None,
                    expected_error={"category": category, "code": None, "message_contains": message},
                    options={"contract": "native component identity; no conversion or fallback"},
                    owner="candidate" if local_id == "truncated-codestream" else "native",
                ),
                "expectation": {"support_classification": "explicit-rejection", "outcome": "failure", "failure_phase": "parse", "destination_mutation": "must-remain-unchanged"},
            }
        )
    if {fixture["id"] for fixture in fixtures} != JP0_IDS:
        raise RuntimeError("canonical JP0 record set is incomplete")
    return fixtures


def run_canonical_verifier() -> None:
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "fixture_manifest.py"), "--repository-root", str(ROOT), str(CANONICAL_MANIFEST)],
        cwd=ROOT,
        check=True,
    )


def update_canonical_manifest(fixtures: list[dict[str, object]]) -> None:
    document = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
    retained = [fixture for fixture in document["fixtures"] if fixture["id"] not in JP0_IDS]
    document["fixtures"] = retained + fixtures
    CANONICAL_MANIFEST.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    run_canonical_verifier()


def verify_canonical() -> None:
    run_canonical_verifier()
    document = json.loads(CANONICAL_MANIFEST.read_text(encoding="utf-8"))
    fixtures = {
        fixture["id"]: fixture
        for fixture in document["fixtures"]
        if fixture["id"] in JP0_IDS
    }
    if fixtures.keys() != JP0_IDS:
        raise SystemExit(
            f"canonical JP0 fixture set differs: expected {sorted(JP0_IDS)}, "
            f"observed {sorted(fixtures)}"
        )
    for identifier, fixture in fixtures.items():
        source = fixture["source"]
        license_record = source["license"]
        if source["provenance"]["kind"] != "first-party":
            raise SystemExit(f"canonical JP0 fixture is not first-party: {identifier}")
        if (
            license_record["name"] != "Apache License 2.0"
            or license_record["redistribution"] != "allowed"
            or license_record["required_notice"] is not None
        ):
            raise SystemExit(f"canonical JP0 license is incorrect: {identifier}")
        gdal_identity = fixture["recipe"]["options"].get(
            "gdal_codestream_identity"
        )
        if gdal_identity != {
            "name": "GDAL",
            "version": GDAL_VERSION,
            "driver": JP2OPENJPEG_DRIVER,
        }:
            raise SystemExit(
                f"canonical JP0 GDAL codestream identity is incorrect: {identifier}"
            )
        if fixture["recipe"]["kind"] == "generation" and fixture["recipe"][
            "tool"
        ] != {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL}:
            raise SystemExit(
                f"canonical JP0 GDAL recipe tool is incorrect: {identifier}"
            )

    positive_ids = {
        "jpeg2000.jp0-raw-u8-c4-tiled-rpcl",
        "jpeg2000.jp0-raw-u8-c4-tiled-rpcl-resolution-discard1",
    }
    for identifier in positive_ids:
        fixture = fixtures[identifier]
        if (
            fixture["oracle"]["driver"]["observed"] != "JP2OpenJPEG"
            or fixture["oracle"]["producer"]
            != {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL}
            or fixture["expectation"]["outcome"] != "success"
            or fixture["expectation"]["support_classification"]
            != "qualified-candidate"
        ):
            raise SystemExit(f"canonical JP0 positive contract is incorrect: {identifier}")

    negative_ids = JP0_IDS - positive_ids
    gap_ids: set[str] = set()
    for identifier in negative_ids:
        fixture = fixtures[identifier]
        expectation = fixture["expectation"]
        if (
            expectation["support_classification"] != "explicit-rejection"
            or expectation["outcome"] != "failure"
            or expectation["failure_phase"] != "parse"
            or expectation["destination_mutation"] != "must-remain-unchanged"
            or fixture["oracle"]["expected_error"] is None
        ):
            raise SystemExit(f"canonical JP0 rejection contract is incorrect: {identifier}")
        driver = fixture["oracle"]["driver"]["observed"]
        owner = {
            "cuRaster-native-jpeg2000-inspector": "native",
            "cuRaster-private-jpeg2000-candidate-probe": "candidate",
        }.get(driver)
        if owner is None:
            raise SystemExit(
                f"canonical JP0 rejection oracle driver is incorrect: {identifier}"
            )
        expected_name = (
            "cuRaster native JPEG2000 inspection"
            if owner == "native"
            else "cuRaster private JPEG2000 candidate probe"
        )
        if fixture["oracle"]["producer"] != {
            "name": expected_name,
            "version": f"cuRaster {LIBRARY_VERSION}",
        } or fixture["oracle"]["options"].get(
            "producer_revision"
        ) != oracle_producer_revision(owner):
            raise SystemExit(
                f"canonical JP0 rejection oracle identity is incorrect: {identifier}"
            )
        gap = fixture["recipe"]["options"].get("known_investigation_gap")
        if gap is not None:
            gap_ids.add(identifier)
            if (
                gap.get("backend") != "retained-nvimagecodec-nvjpeg2k"
                or gap.get("observed")
                != "accepted-without-unchanged-component-proof"
                or gap.get("promotion_eligible") is not False
            ):
                raise SystemExit(f"canonical JP0 gap contract is incorrect: {identifier}")
    expected_gap_ids = {"jpeg2000.jp0-unsupported-subsampled-ycbcr420-c3"}
    if gap_ids != expected_gap_ids:
        raise SystemExit(
            f"canonical JP0 investigation gaps differ: expected {sorted(expected_gap_ids)}, "
            f"observed {sorted(gap_ids)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--update-checked-in", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.update_checked_in and args.output:
        parser.error("--output and --update-checked-in are mutually exclusive")
    directory = CHECKED_IN if args.update_checked_in else args.output
    if args.verify:
        if args.output is not None:
            parser.error("--verify validates the canonical checked-in manifest; omit --output")
        verify_canonical()
        print(f"verified canonical JP0 records in {CANONICAL_MANIFEST}")
        return
    if directory is None:
        directory = Path(tempfile.mkdtemp(prefix="cugeo-raster-jp0-"))
    directory = directory.resolve()
    if directory == CHECKED_IN:
        with tempfile.TemporaryDirectory(prefix="cugeo-raster-jp0-stage-") as temporary:
            staged = Path(temporary)
            records, gdal_version = generate(staged)
            verify_generated(staged, records)
            for path in staged.iterdir():
                shutil.copy2(path, directory / path.name)
        update_canonical_manifest(canonical_fixtures(records, gdal_version))
    else:
        records, _gdal_version = generate(directory)
        verify_generated(directory, records)
    print(f"generated and verified JP0 artifacts in {directory}")


if __name__ == "__main__":
    main()
