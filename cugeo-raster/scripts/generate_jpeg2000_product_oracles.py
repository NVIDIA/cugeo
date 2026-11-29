#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate exact GDAL JP2OpenJPEG oracles for a pinned Sentinel-2 B02."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
from typing import Any, NoReturn


ROOT = pathlib.Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "benchmarks/data/product-qualification-inputs-v1.json"
L2A_DATASET_ID = "sentinel2.l2a-s2b-31udq-20200624-n0500"
L1C_DATASET_ID = "sentinel2.l1c-s2a-19tcg-20260912-n0512"
L1C_B02_MEMBER = (
    "S2A_MSIL1C_20260912T153711_N0512_R111_T19TCG_20260912T204527.SAFE"
    "/GRANULE/L1C_T19TCG_A058624_20260912T153709"
    "/IMG_DATA/T19TCG_20260912T153711_B02.jp2"
)


def fail(message: str) -> NoReturn:
    raise SystemExit(message)


def qualification_profiles() -> list[dict[str, Any]]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    datasets = {item["id"]: item for item in manifest["datasets"]}

    l2a = datasets[L2A_DATASET_ID]
    l2a_asset = next(item for item in l2a["assets"] if item["id"] == "b02-10m-jp2")
    profiles = [
        {
            "dataset_id": L2A_DATASET_ID,
            "processing_level": "L2A",
            "bytes": l2a_asset["bytes"],
            "sha256": l2a_asset["sha256"],
            "dimensions": [
                (10980, 10980),
                (5490, 5490),
                (2745, 2745),
                (1373, 1373),
                (687, 687),
            ],
            "oracle_sha256": None,
            "roi_sha256": None,
        }
    ]

    l1c = datasets[L1C_DATASET_ID]
    archive = next(item for item in l1c["assets"] if item["id"] == "safe-archive")
    member = next(
        item for item in archive["archive_members"] if item["name"] == L1C_B02_MEMBER
    )
    profiles.append(
        {
            "dataset_id": L1C_DATASET_ID,
            "processing_level": "L1C",
            "bytes": member["bytes"],
            "sha256": member["sha256"],
            "dimensions": [
                (10980, 10980),
                (5490, 5490),
                (2745, 2745),
                (1373, 1373),
                (687, 687),
            ],
            "oracle_sha256": [
                "ba136b76baf09af7755801682bd0853cc35e844e69a77dafd35125da8418daff",
                "9084a7b04a827517f45cfba26218ea42a6b97aa715b1f12395d31e09f5b7067c",
                "01ae2ebed058031534a5c57f5aeeba2427d4e9aee0a525508bd8dde0a9e992e2",
                "eb7f3b1461303150ad25188d6436e1288ae5e8a301791933d00cdba1660b1bd8",
                "0dfcb403b7e3c842c09dd0f3e66772f0c9adffcb2375f5993ffcd93d1f7a43ff",
            ],
            "roi_sha256": "cb610d17d597a1833cd77be04f5a08f295b7fa9427b86c23ff20aac71f756be0",
        }
    )
    return profiles


def source_sha256(source: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with source.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_profile(
    source: pathlib.Path, profiles: list[dict[str, Any]]
) -> dict[str, Any]:
    size = source.stat().st_size
    digest = source_sha256(source)
    for profile in profiles:
        if profile["bytes"] == size and profile["sha256"] == digest:
            return profile
    fail(
        "Sentinel-2 B02 byte length/SHA-256 does not match a pinned qualification input"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=pathlib.Path)
    parser.add_argument("output", nargs="?", type=pathlib.Path)
    parser.add_argument("--check-contract", action="store_true")
    arguments = parser.parse_args()
    profiles = qualification_profiles()
    if arguments.check_contract:
        if arguments.source is not None or arguments.output is not None:
            parser.error("--check-contract does not accept source or output paths")
        print(
            json.dumps(
                {
                    "profiles": [
                        {
                            "dataset_id": item["dataset_id"],
                            "processing_level": item["processing_level"],
                            "bytes": item["bytes"],
                            "sha256": item["sha256"],
                        }
                        for item in profiles
                    ],
                    "status": "passed",
                },
                sort_keys=True,
            )
        )
        return 0
    if arguments.source is None or arguments.output is None:
        parser.error("SOURCE.jp2 and OUTPUT_DIRECTORY are required")
    source = arguments.source.resolve()
    output = arguments.output.resolve()
    profile = select_profile(source, profiles)

    from osgeo import gdal

    gdal.UseExceptions()
    image = gdal.Open(str(source), gdal.GA_ReadOnly)
    if image is None or image.GetDriver().ShortName != "JP2OpenJPEG":
        fail("GDAL JP2OpenJPEG is required as the external oracle")
    band = image.GetRasterBand(1)
    expected = profile["dimensions"]
    if (image.RasterXSize, image.RasterYSize, image.RasterCount) != (*expected[0], 1):
        fail("Sentinel-2 B02 native shape does not match the pinned profile")
    if band.DataType != gdal.GDT_UInt16 or band.GetOverviewCount() != 4:
        fail("Sentinel-2 B02 dtype/overview count does not match the pinned profile")
    output.mkdir(parents=True, exist_ok=True)
    records = []
    for discard, dimensions in enumerate(expected):
        oracle_band = band if discard == 0 else band.GetOverview(discard - 1)
        if (oracle_band.XSize, oracle_band.YSize) != dimensions:
            fail(f"discard {discard} dimensions do not match the pinned profile")
        payload = oracle_band.ReadRaster(
            0,
            0,
            dimensions[0],
            dimensions[1],
            buf_xsize=dimensions[0],
            buf_ysize=dimensions[1],
            buf_type=gdal.GDT_UInt16,
        )
        expected_bytes = dimensions[0] * dimensions[1] * 2
        if payload is None or len(payload) != expected_bytes:
            fail(f"discard {discard} oracle byte count is invalid")
        path = output / f"b02-discard-{discard}.u16le"
        path.write_bytes(payload)
        record = {
            "discard_levels": discard,
            "width": dimensions[0],
            "height": dimensions[1],
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
        }
        if (
            profile["oracle_sha256"] is not None
            and record["sha256"] != profile["oracle_sha256"][discard]
        ):
            fail(
                f"discard {discard} GDAL oracle differs from the pinned hash"
            )
        records.append(record)
    native = (output / "b02-discard-0.u16le").read_bytes()
    x, y, width, height = 137, 211, 513, 377
    row_bytes = expected[0][0] * 2
    roi = b"".join(
        native[(y + row) * row_bytes + x * 2 : (y + row) * row_bytes + (x + width) * 2]
        for row in range(height)
    )
    roi_sha256 = hashlib.sha256(roi).hexdigest()
    if profile["roi_sha256"] is not None and roi_sha256 != profile["roi_sha256"]:
        fail("native ROI GDAL oracle differs from the pinned hash")
    print(
        json.dumps(
            {
                "oracle": "GDAL JP2OpenJPEG",
                "gdal_version": gdal.VersionInfo("RELEASE_NAME"),
                "dataset_id": profile["dataset_id"],
                "processing_level": profile["processing_level"],
                "source_sha256": profile["sha256"],
                "cases": records,
                "roi": {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "bytes": len(roi),
                    "sha256": roi_sha256,
                },
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
