#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic annual-state imagery/QA stacks for characterization."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import shutil
import tempfile
from typing import Any

import numpy as np
from osgeo import gdal, osr


PROFILES = {
    "smoke": {"size": 512, "scenes": 3},
    "standard": {"size": 4096, "scenes": 12},
    "large": {"size": 16384, "scenes": 24},
    "xlarge": {"size": 32768, "scenes": 24},
}
DEFAULT_SEED = 20260914
MIB = 1024**2
GIB = 1024**3
TIB = 1024**4
QA_CLOUD = np.uint16(1)
QA_SHADOW = np.uint16(2)
QA_GAP = np.uint16(4)


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(MIB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(value.stat().st_size for value in path.rglob("*") if value.is_file())


def recipe(arguments: argparse.Namespace) -> dict[str, Any]:
    profile = PROFILES[arguments.profile]
    return {
        "generator": "scripts/generate_annual_state.py",
        "generator_schema_version": 1,
        "profile": arguments.profile,
        "geometry": arguments.geometry,
        "size": profile["size"],
        "scenes": profile["scenes"],
        "bands": 4,
        "imagery_dtype": "uint16",
        "qa_dtype": "uint16",
        "tile_size": arguments.tile_size,
        "seed": arguments.seed,
        "epsg": 5070,
        "base_transform": [-2361915.0, 30.0, 0.0, 3177735.0, 0.0, -30.0],
        "qa_bits": {"cloud": 1, "shadow": 2, "gap_or_missing_swath": 4},
    }


def estimate_bytes(recipe_value: dict[str, Any]) -> int:
    # Four UInt16 image bands plus one UInt16 QA band. TIFF metadata overhead
    # is covered by a conservative one-percent publication allowance.
    payload = recipe_value["size"] ** 2 * recipe_value["scenes"] * 5 * 2
    return (payload * 101 + 99) // 100


def nearest_existing_parent(path: pathlib.Path) -> pathlib.Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def preflight(
    data_root: pathlib.Path,
    output: pathlib.Path,
    estimated: int,
    minimum_free: int,
    corpus_cap: int,
) -> dict[str, int | str]:
    parent = nearest_existing_parent(output.parent)
    if not parent.is_dir() or not os.access(parent, os.W_OK):
        raise RuntimeError(f"output parent is not writable: {parent}")
    usage = shutil.disk_usage(parent)
    retained = directory_bytes(data_root / "corpus") + directory_bytes(data_root / "results")
    if retained + estimated > corpus_cap:
        raise RuntimeError(
            f"estimated retained bytes {retained + estimated} exceed cap {corpus_cap}"
        )
    if usage.free - estimated < minimum_free:
        raise RuntimeError(
            f"free-space reserve would be violated: free={usage.free}, estimate={estimated}, reserve={minimum_free}"
        )
    return {
        "filesystem_path": str(parent.resolve()),
        "free_bytes_before": usage.free,
        "estimated_new_bytes": estimated,
        "minimum_free_bytes_after": minimum_free,
        "retained_bytes_before": retained,
        "retained_byte_cap": corpus_cap,
    }


def imagery_block(
    x: int, y: int, width: int, height: int, scene: int, seed: int
) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.uint64)
    xx += x
    yy += y
    values = np.empty((height, width, 4), dtype=np.uint16)
    for band in range(4):
        raw = (
            xx * np.uint64(17 + band * 6)
            + yy * np.uint64(29 + band * 8)
            + np.uint64(scene * 977 + band * 4093 + seed)
        )
        raw ^= raw >> np.uint64(15)
        raw *= np.uint64(0x7FEB352D)
        raw ^= raw >> np.uint64(13)
        values[:, :, band] = (raw % np.uint64(10001)).astype(np.uint16)
    return values


def qa_block(
    x: int, y: int, width: int, height: int, scene: int, seed: int, size: int
) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.uint64)
    xx += x
    yy += y
    selector = xx * np.uint64(37) + yy * np.uint64(19) + np.uint64(seed + scene * 101)
    qa = np.zeros((height, width), dtype=np.uint16)
    qa[(selector % np.uint64(23)) < np.uint64(4)] |= QA_CLOUD
    qa[(selector % np.uint64(47)) < np.uint64(3)] |= QA_SHADOW
    qa[((xx + np.uint64(scene * 67)) % np.uint64(701)) < np.uint64(19)] |= QA_GAP
    if scene % 5 == 4:
        swath_start = (scene * 211 + seed) % size
        qa[(xx >= swath_start) & (xx < swath_start + 31)] |= QA_GAP
    return qa


def scene_offsets(scene: int, geometry: str) -> tuple[float, float]:
    if geometry == "aligned":
        return 0.0, 0.0
    return ((scene % 5) - 2) * 0.25, (((scene * 3) % 5) - 2) * 0.25


def create_tiff(
    path: pathlib.Path,
    *,
    size: int,
    bands: int,
    tile_size: int,
    transform: list[float],
) -> Any:
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(
        str(path),
        size,
        size,
        bands,
        gdal.GDT_UInt16,
        options=[
            "TILED=YES",
            f"BLOCKXSIZE={tile_size}",
            f"BLOCKYSIZE={tile_size}",
            "INTERLEAVE=PIXEL" if bands > 1 else "INTERLEAVE=BAND",
            "COMPRESS=NONE",
            "BIGTIFF=IF_SAFER",
        ],
    )
    if dataset is None:
        raise RuntimeError(f"GDAL failed to create {path}")
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromEPSG(5070)
    dataset.SetSpatialRef(spatial_reference)
    dataset.SetGeoTransform(transform)
    return dataset


def write_scene(
    root: pathlib.Path, recipe_value: dict[str, Any], scene: int
) -> dict[str, Any]:
    size = recipe_value["size"]
    tile_size = recipe_value["tile_size"]
    offset_x, offset_y = scene_offsets(scene, recipe_value["geometry"])
    transform = list(recipe_value["base_transform"])
    transform[0] += offset_x * transform[1]
    transform[3] += offset_y * transform[5]
    imagery_relative = pathlib.Path(f"scene-{scene:03d}-image.tif")
    qa_relative = pathlib.Path(f"scene-{scene:03d}-qa.tif")
    imagery = create_tiff(
        root / imagery_relative,
        size=size,
        bands=4,
        tile_size=tile_size,
        transform=transform,
    )
    qa = create_tiff(
        root / qa_relative,
        size=size,
        bands=1,
        tile_size=tile_size,
        transform=transform,
    )
    imagery.SetMetadata({"CUGEO_RASTER_FIXTURE_ROLE": "imagery", "CUGEO_RASTER_SCENE": str(scene)})
    qa.SetMetadata({"CUGEO_RASTER_FIXTURE_ROLE": "explicit-qa", "CUGEO_RASTER_SCENE": str(scene)})
    for y in range(0, size, tile_size):
        height = min(tile_size, size - y)
        for x in range(0, size, tile_size):
            width = min(tile_size, size - x)
            pixels = imagery_block(x, y, width, height, scene, recipe_value["seed"])
            quality = qa_block(
                x, y, width, height, scene, recipe_value["seed"], size
            )
            for band in range(4):
                if imagery.GetRasterBand(band + 1).WriteArray(pixels[:, :, band], x, y) != 0:
                    raise RuntimeError("failed writing imagery block")
            if qa.GetRasterBand(1).WriteArray(quality, x, y) != 0:
                raise RuntimeError("failed writing QA block")
    imagery.FlushCache()
    qa.FlushCache()
    imagery = None
    qa = None
    acquired = dt.datetime(2025, 1, 8, tzinfo=dt.timezone.utc) + dt.timedelta(days=16 * scene)
    return {
        "ordinal": scene,
        "scene_id": 10_000 + scene,
        "acquired": acquired.isoformat().replace("+00:00", "Z"),
        "timestamp_seconds": int(acquired.timestamp()),
        "imagery": str(imagery_relative),
        "qa": str(qa_relative),
        "imagery_bytes": (root / imagery_relative).stat().st_size,
        "qa_bytes": (root / qa_relative).stat().st_size,
        "imagery_sha256": sha256_file(root / imagery_relative),
        "qa_sha256": sha256_file(root / qa_relative),
        "transform": transform,
        "destination_to_source": [-offset_x, 1.0, 0.0, -offset_y, 0.0, 1.0],
    }


def validate_existing(output: pathlib.Path, expected_recipe: dict[str, Any]) -> dict[str, Any]:
    manifest_path = output / "manifest.json"
    complete = output / "COMPLETE"
    if not manifest_path.is_file() or not complete.is_file():
        raise RuntimeError(f"refusing to overwrite incomplete or foreign corpus: {output}")
    completion = json.loads(complete.read_text())
    if completion.get("manifest_sha256") != sha256_file(manifest_path):
        raise RuntimeError(f"existing completion marker does not match manifest: {output}")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("recipe") != expected_recipe:
        raise RuntimeError(f"refusing to overwrite corpus with a different manifest: {output}")
    for scene in manifest["scenes"]:
        for role in ("imagery", "qa"):
            path = output / scene[role]
            if not path.is_file() or sha256_file(path) != scene[f"{role}_sha256"]:
                raise RuntimeError(f"existing corpus validation failed: {path}")
            dataset = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_READONLY)
            expected_bands = 4 if role == "imagery" else 1
            if (
                dataset is None
                or dataset.RasterXSize != expected_recipe["size"]
                or dataset.RasterYSize != expected_recipe["size"]
                or dataset.RasterCount != expected_bands
                or dataset.GetRasterBand(1).DataType != gdal.GDT_UInt16
            ):
                raise RuntimeError(f"existing corpus metadata validation failed: {path}")
            dataset = None
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--profile", choices=PROFILES, default="standard")
    parser.add_argument("--geometry", choices=("aligned", "affine"), default="aligned")
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--minimum-free-bytes", type=int, default=TIB)
    parser.add_argument("--retained-byte-cap", type=int, default=400 * GIB)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if arguments.tile_size < 16 or arguments.tile_size % 16:
        parser.error("--tile-size must be a positive multiple of 16")
    recipe_value = recipe(arguments)
    recipe_encoded = json.dumps(recipe_value, sort_keys=True, separators=(",", ":")).encode()
    recipe_id = hashlib.sha256(recipe_encoded).hexdigest()[:16]
    output = arguments.data_root / "corpus" / f"state-{arguments.geometry}" / recipe_id
    estimated = estimate_bytes(recipe_value)
    dry_run = {
        "schema_version": 1,
        "recipe_id": recipe_id,
        "output": str(output),
        "recipe": recipe_value,
        "estimated_bytes": estimated,
        "minimum_free_bytes_after": arguments.minimum_free_bytes,
        "retained_byte_cap": arguments.retained_byte_cap,
    }
    if arguments.dry_run:
        print(json.dumps(dry_run, indent=2, sort_keys=True))
        return
    if output.exists():
        validate_existing(output, recipe_value)
        print(
            json.dumps(
                {
                    "status": "reused",
                    "output": str(output),
                    "manifest": str(output / "manifest.json"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return
    preflight_value = preflight(
        arguments.data_root,
        output,
        estimated,
        arguments.minimum_free_bytes,
        arguments.retained_byte_cap,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{recipe_id}.", dir=output.parent))
    try:
        scenes = [write_scene(temporary, recipe_value, scene) for scene in range(recipe_value["scenes"])]
        actual = directory_bytes(temporary)
        manifest = dry_run | {
            "status": "complete",
            "preflight": preflight_value,
            "actual_bytes": actual,
            "scenes": scenes,
        }
        (temporary / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (temporary / "COMPLETE").write_text(
            json.dumps({"manifest_sha256": sha256_file(temporary / "manifest.json")}, sort_keys=True) + "\n"
        )
        # Reopen every file and validate shape/type before publishing the sibling.
        for scene in scenes:
            for role, bands in (("imagery", 4), ("qa", 1)):
                dataset = gdal.OpenEx(str(temporary / scene[role]), gdal.OF_RASTER | gdal.OF_READONLY)
                if (
                    dataset is None
                    or dataset.RasterXSize != recipe_value["size"]
                    or dataset.RasterYSize != recipe_value["size"]
                    or dataset.RasterCount != bands
                    or dataset.GetRasterBand(1).DataType != gdal.GDT_UInt16
                ):
                    raise RuntimeError(f"generated {role} validation failed for scene {scene['ordinal']}")
                dataset = None
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({"status": "generated", "output": str(output), "manifest": str(output / "manifest.json")}, indent=2, sort_keys=True))


if __name__ == "__main__":
    gdal.UseExceptions()
    main()
