#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate synthetic component qualification fixtures; verify scratch manifests offline.

Outputs lossless JP2/J2K, source/oracle BIP bytes and SOURCE_MANIFEST.json under
--output. GDAL 3.8.4 JP2OpenJPEG owns decoded expectations. No authentic
Sentinel data or scientific validity meaning is assigned to these samples.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from scripts.fixture_manifest import verify_manifest
from scripts.generate_jpeg2000_qualification import (
    GDAL_VERSION_LABEL, ROOT, bip_bytes, create_copy, deterministic_bytes,
    file_record, overview_bip_bytes, require_jp2openjpeg, sha256, structure,
)

PROVENANCE_DATE = "2026-10-29"
CHECKED_IN = ROOT / "tests/data/jpeg2000_components"
PROFILES = tuple((bits, bands, container, 37, 23) for bits in (1, 8)
                 for bands in (1, 3, 4, 9) for container in ("jp2", "j2k")) + tuple(
                     (bits, 9, "jp2", 257, 193) for bits in (1, 8))


def verification_root(output: Path) -> Path:
    """The root `output`'s manifest verifies under: the library for the checked-in directory, else `output`."""
    return ROOT if output.resolve() == CHECKED_IN else output.resolve()


def generate(output: Path) -> Path:
    gdal, driver = require_jp2openjpeg()
    output.mkdir(parents=True, exist_ok=True)
    root = verification_root(output)
    if root == output.resolve():
        shutil.copyfile(ROOT / "LICENSE", output / "LICENSE")
    license_file = file_record(os.path.relpath(root / "LICENSE", output.resolve()), sha256(ROOT / "LICENSE"),
                               "text/plain")
    shutil.copyfile(Path(__file__), output / Path(__file__).name)
    records = []
    for bits, bands, container, width, height in PROFILES:
        name = ("large-" if width > 128 else "") + f"u{bits}-c{bands}" + ("-raw" if container == "j2k" else "")
        source = gdal.GetDriverByName("MEM").Create("", width, height, bands, gdal.GDT_Byte)
        planes = []
        for band in range(bands):
            samples = (
                bytes(int((x + 3 * y + band) % (band + 2) == 0)
                      for y in range(height) for x in range(width))
                if bits == 1 else deterministic_bytes(width, height, band)
            )
            planes.append(samples)
            source.GetRasterBand(band + 1).WriteRaster(0, 0, width, height, samples)
        if len(set(planes)) != bands or any(len(set(plane)) < 2 for plane in planes):
            raise RuntimeError("fixture must distinguish components and values")
        raw = bytes(planes[b][p] for p in range(width * height) for b in range(bands))
        (output / f"{name}.source.bip").write_bytes(raw)
        block = 128 if width > 128 else 32
        options = [f"CODEC={container.upper()}", "REVERSIBLE=YES", "QUALITY=100", "YCC=NO",
                   "RESOLUTIONS=2", f"BLOCKXSIZE={block}", f"BLOCKYSIZE={block}",
                   "GeoJP2=NO", "GMLJP2=NO", f"NBITS={bits}"]
        encoded = output / f"{name}.{container}"
        create_copy(driver, encoded, source, options)
        decoded = gdal.OpenEx(str(encoded), allowed_drivers=["JP2OpenJPEG"])
        if decoded.GetDriver().ShortName != "JP2OpenJPEG":
            raise RuntimeError("wrong oracle driver")
        if (decoded.RasterXSize, decoded.RasterYSize, decoded.RasterCount) != (width, height, bands):
            raise RuntimeError("GDAL dimensions changed")
        for band in range(1, bands + 1):
            observed = decoded.GetRasterBand(band).GetMetadataItem("NBITS", "IMAGE_STRUCTURE")
            if int(observed or 8) != bits:
                raise RuntimeError("GDAL stored precision differs")
        oracle = bip_bytes(decoded, gdal, gdal.GDT_Byte)
        if not oracle or oracle != raw:
            raise RuntimeError("lossless GDAL roundtrip differs")
        oracle_path = output / f"{name}.oracle.bip"
        oracle_path.write_bytes(oracle)
        def record(path, media="application/octet-stream"):
            return file_record(path.name, sha256(path), media)
        oracle_options = {"layout": "tight-bip", "color_conversion": "none"}
        if width > 128:
            reduced_width, reduced_height, reduced = overview_bip_bytes(decoded, 0)
            reduced_path = output / f"{name}.reduced.bip"
            reduced_path.write_bytes(reduced)
            oracle_options.update(reduced_pixels=record(reduced_path),
                                  reduced_shape=[reduced_height, reduced_width, bands])
        source_record = record(output / f"{name}.source.bip")
        records.append({
            "id": name, "artifact": record(encoded, "image/jp2" if container == "jp2" else "image/j2c"),
            "source": {
                "id": f"synthetic-{name}", "file": source_record,
                "provenance": {"kind": "first-party", "origin": "cuGeo repository",
                    "revision": sha256(Path(__file__)),
                    "retrieved_on": PROVENANCE_DATE,
                    "description": "Deterministic x/y/component integer samples; synthetic codec evidence."},
                "license": {"name": "Apache License 2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
                    "record": license_file,
                    "redistribution": "allowed", "required_notice": None}},
            "recipe": {"kind": "generation", "id": name, "version": "1.0.0", "seed": 0,
                "tool": {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL},
                "command": ["python", "-m", "scripts.generate_jpeg2000_components", "--output", "."],
                "options": {"creation_options": options},
                "inputs": [source_record, record(output / Path(__file__).name, "text/x-python")]},
            "structure": {**structure(width=width, height=height, components=bands,
                dtype="uint8", sample_bits=bits, levels=2, block=(block, block),
                compression="jpeg2000-reversible", metadata={"authority": "none"}), "container": container},
            "oracle": {"producer": {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL},
                "driver": {"required": "JP2OpenJPEG", "observed": "JP2OpenJPEG"},
                "options": oracle_options,
                "pixels": record(oracle_path), "status": None, "expected_error": None},
            "expectation": {"support_classification": "qualified-candidate", "outcome": "success",
                "failure_phase": None, "destination_mutation": "expected-output"}})
    manifest = output / "SOURCE_MANIFEST.json"
    manifest.write_text(json.dumps({"$schema": "https://curaster.local/schemas/fixture-oracle-manifest-v1.json",
        "manifest_type": "curaster-fixture-oracle-manifest", "schema_version": 1,
        "fixtures": records}, indent=2) + "\n")
    verify(output)
    return manifest


def verify(output: Path):
    manifest = verify_manifest(output / "SOURCE_MANIFEST.json", repository_root=verification_root(output))
    fixtures = manifest["fixtures"]
    profiles = {(f["structure"]["sample_bits"], f["structure"]["components"],
                 f["structure"]["container"], f["structure"]["width"],
                 f["structure"]["height"]) for f in fixtures}
    if len(fixtures) != len(PROFILES) or profiles != set(PROFILES):
        raise RuntimeError("empty, duplicate or incomplete fixture population")
    for fixture in fixtures:
        shape = fixture["structure"]
        expected = (output / fixture["oracle"]["pixels"]["path"]).read_bytes()
        if not expected or len(expected) != shape["width"] * shape["height"] * shape["components"]:
            raise RuntimeError("empty or wrong oracle extent")
        reduced = fixture["oracle"]["options"]
        if shape["width"] > 128:
            reduced_path = output / reduced["reduced_pixels"]["path"]
            if (sha256(reduced_path) != reduced["reduced_pixels"]["sha256"]
                    or len(reduced_path.read_bytes()) != ((shape["width"] + 1) // 2)
                    * ((shape["height"] + 1) // 2) * shape["components"]):
                raise RuntimeError("reduced oracle hash or extent differs")
        provenance = fixture["source"]["provenance"]
        if (provenance["kind"], provenance["retrieved_on"]) != ("first-party", PROVENANCE_DATE):
            raise RuntimeError("synthetic resource provenance differs")
        license_record = fixture["source"]["license"]
        if license_record["record"]["sha256"] != sha256(ROOT / "LICENSE"):
            raise RuntimeError("synthetic resource licence differs")
        for producer in (fixture["recipe"]["tool"], fixture["oracle"]["producer"]):
            if producer != {"name": "GDAL JP2OpenJPEG", "version": GDAL_VERSION_LABEL}:
                raise RuntimeError("GDAL producer identity differs")
    return fixtures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify(args.output)
    else:
        generate(args.output)
