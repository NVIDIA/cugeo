#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate deterministic synthetic GeoTIFF variants and multi-file stacks.

GDAL is used only by this offline benchmark-fixture generator.  The generated
tree is ignored and must not become a cugeo-raster runtime or test dependency.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
from osgeo import gdal, osr


DTYPES: dict[str, tuple[int, Any]] = {
    "uint8": (gdal.GDT_Byte, np.uint8),
    "uint16": (gdal.GDT_UInt16, np.uint16),
    "float32": (gdal.GDT_Float32, np.float32),
}
TIB = 1024**4


def parse_csv(value: str, cast: Any) -> list[Any]:
    return [cast(part) for part in value.split(",") if part]


def digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def directory_bytes(path: pathlib.Path) -> int:
    if not path.exists():
        return 0
    return sum(value.stat().st_size for value in path.rglob("*") if value.is_file())


def block_values(
    x: int,
    y: int,
    width: int,
    height: int,
    bands: int,
    scene: int,
    entropy: str,
    dtype: str,
    seed: int,
) -> np.ndarray:
    yy, xx = np.indices((height, width), dtype=np.uint64)
    xx += x
    yy += y
    values = np.empty((height, width, bands), dtype=DTYPES[dtype][1])
    for band in range(bands):
        gradient = (
            xx * (17 + band * 2)
            + yy * (29 + band * 4)
            + scene * 997
            + band * 4093
            + seed
        )
        hashed = gradient.copy()
        hashed ^= hashed >> np.uint64(16)
        hashed *= np.uint64(0x7FEB352D)
        hashed ^= hashed >> np.uint64(15)
        hashed *= np.uint64(0x846CA68B)
        hashed ^= hashed >> np.uint64(16)
        if entropy == "low":
            raw = (gradient // 64) % 1024
        elif entropy == "mixed":
            raw = (gradient + (hashed & 0x3FF)) % 16384
        else:
            raw = hashed
        if dtype == "uint8":
            values[:, :, band] = (raw & 0xFF).astype(np.uint8)
        elif dtype == "uint16":
            values[:, :, band] = (raw & 0xFFFF).astype(np.uint16)
        else:
            values[:, :, band] = ((raw & 0xFFFF).astype(np.float32) / 65535.0) * 2.0 - 1.0
    return values


def write_fixture(
    path: pathlib.Path,
    size: int,
    bands: int,
    dtype: str,
    entropy: str,
    compression: str,
    tile: int,
    planar: str,
    scene: int,
    seed: int,
) -> dict[str, Any]:
    driver = gdal.GetDriverByName("GTiff")
    options = [
        "TILED=YES",
        f"BLOCKXSIZE={tile}",
        f"BLOCKYSIZE={tile}",
        f"INTERLEAVE={planar}",
        f"COMPRESS={compression}",
        "BIGTIFF=IF_SAFER",
    ]
    if compression in {"DEFLATE", "LZW", "ZSTD"}:
        options.extend(("PREDICTOR=2" if dtype != "float32" else "PREDICTOR=3", "NUM_THREADS=ALL_CPUS"))
    dataset = driver.Create(str(path), size, size, bands, DTYPES[dtype][0], options)
    if dataset is None:
        raise RuntimeError(f"failed to create {path}")
    spatial_reference = osr.SpatialReference()
    spatial_reference.ImportFromEPSG(32610)
    dataset.SetSpatialRef(spatial_reference)
    dataset.SetGeoTransform((496785.0, 30.0, 0.0, 5435415.0, 0.0, -30.0))
    dataset.SetMetadata(
        {
            "CUGEO_RASTER_BENCHMARK_GENERATOR": "generate_benchmark_matrix.py",
            "CUGEO_RASTER_BENCHMARK_ENTROPY": entropy,
            "CUGEO_RASTER_BENCHMARK_SCENE": str(scene),
        }
    )
    for y in range(0, size, tile):
        height = min(tile, size - y)
        for x in range(0, size, tile):
            width = min(tile, size - x)
            values = block_values(
                x, y, width, height, bands, scene, entropy, dtype, seed
            )
            for band in range(bands):
                if dataset.GetRasterBand(band + 1).WriteArray(values[:, :, band], x, y) != 0:
                    raise RuntimeError(f"failed writing {path} at {x},{y}, band {band}")
    dataset.FlushCache()
    dataset = None
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest(path),
        "metadata": {
            "width": size,
            "height": size,
            "bands": bands,
            "dtype": dtype,
            "compression": compression.lower(),
            "tile_width": tile,
            "tile_height": tile,
            "planar": planar.lower(),
            "scene": scene,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path)
    parser.add_argument("--sizes", default="2048")
    parser.add_argument("--bands", default="1,3")
    parser.add_argument("--dtypes", default="uint8,uint16,float32")
    parser.add_argument("--entropy", default="low,mixed,high")
    parser.add_argument("--compression", default="NONE,DEFLATE,ZSTD")
    parser.add_argument("--tiles", default="128,256,512")
    parser.add_argument("--planar", default="PIXEL,BAND")
    parser.add_argument("--scenes", type=int, default=1)
    parser.add_argument("--copy-stack", type=int, default=0, help="make this many byte-identical, distinct-inode copies of scene 0")
    parser.add_argument("--seed", type=int, default=20260914)
    parser.add_argument("--minimum-free-bytes", type=int, default=TIB)
    parser.add_argument("--retained-byte-cap", type=int, default=400 * 1024**3)
    parser.add_argument("--dry-run", action="store_true")
    arguments = parser.parse_args()
    if arguments.scenes < 1 or arguments.copy_stack < 0:
        parser.error("scene counts must be nonnegative and --scenes must be positive")
    sizes = parse_csv(arguments.sizes, int)
    bands = parse_csv(arguments.bands, int)
    dtypes = parse_csv(arguments.dtypes, str)
    entropies = parse_csv(arguments.entropy, str)
    compressions = [value.upper() for value in parse_csv(arguments.compression, str)]
    tiles = parse_csv(arguments.tiles, int)
    planars = [value.upper() for value in parse_csv(arguments.planar, str)]
    if any(value not in DTYPES for value in dtypes):
        parser.error(f"dtypes must be selected from {sorted(DTYPES)}")
    if any(value not in {"low", "mixed", "high"} for value in entropies):
        parser.error("entropy must be low, mixed, or high")
    if any(value not in {"NONE", "DEFLATE", "LZW", "ZSTD"} for value in compressions):
        parser.error("unsupported compression selection")
    if any(value not in {"PIXEL", "BAND"} for value in planars):
        parser.error("planar must be PIXEL or BAND")
    if not sizes or not bands or not dtypes or not entropies or not compressions or not tiles or not planars:
        parser.error("matrix selections must not be empty")
    if min(sizes + bands + tiles) < 1:
        parser.error("sizes, bands, and tiles must be positive")
    recipe = {
        "generator": "scripts/generate_benchmark_matrix.py",
        "generator_schema_version": 2,
        "generator_revision": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        ).stdout.strip()
        or None,
        "sizes": sizes,
        "bands": bands,
        "dtypes": dtypes,
        "entropy": entropies,
        "compression": compressions,
        "tiles": tiles,
        "planar": planars,
        "scenes": arguments.scenes,
        "copy_stack": arguments.copy_stack,
        "seed": arguments.seed,
    }
    item_sizes = {"uint8": 1, "uint16": 2, "float32": 4}
    estimate = sum(
        size * size * band_count * item_sizes[dtype]
        for size in sizes
        for band_count in bands
        for dtype in dtypes
        for _entropy in entropies
        for _compression in compressions
        for _tile in tiles
        for _planar in planars
    ) * (arguments.scenes + arguments.copy_stack)
    estimate = (estimate * 101 + 99) // 100
    recipe_id = hashlib.sha256(
        json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()[:16]
    output = (
        arguments.output.resolve()
        if arguments.output
        else arguments.data_root.resolve() / "corpus" / "io" / recipe_id
    )
    dry_run = {
        "schema_version": 2,
        "recipe_id": recipe_id,
        "output": str(output),
        "recipe": recipe,
        "estimated_bytes": estimate,
        "minimum_free_bytes_after": arguments.minimum_free_bytes,
        "retained_byte_cap": arguments.retained_byte_cap,
    }
    if arguments.dry_run:
        print(json.dumps(dry_run, indent=2, sort_keys=True))
        return
    if output.exists():
        manifest_path = output / "MANIFEST.json"
        complete_path = output / "COMPLETE"
        if not manifest_path.is_file() or not complete_path.is_file():
            raise RuntimeError(f"refusing to overwrite incomplete or foreign corpus: {output}")
        completion = json.loads(complete_path.read_text())
        if completion.get("manifest_sha256") != digest(manifest_path):
            raise RuntimeError(f"existing completion marker does not match manifest: {output}")
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("recipe") != recipe:
            raise RuntimeError(f"refusing to overwrite corpus with a different manifest: {output}")
        records_by_path = {record["path"]: record for record in manifest["fixtures"]}
        for record in manifest["fixtures"]:
            path = output / record["path"]
            if not path.is_file() or digest(path) != record["sha256"]:
                raise RuntimeError(f"existing fixture validation failed: {path}")
            metadata = record["metadata"]
            if "width" not in metadata and record.get("byte_identical_copy_of"):
                metadata = records_by_path[record["byte_identical_copy_of"]]["metadata"]
            dataset = gdal.OpenEx(str(path), gdal.OF_RASTER | gdal.OF_READONLY)
            if (
                dataset is None
                or dataset.RasterXSize != metadata.get("width")
                or dataset.RasterYSize != metadata.get("height")
                or dataset.RasterCount != metadata.get("bands")
            ):
                raise RuntimeError(f"existing fixture metadata validation failed: {path}")
            dataset = None
        print(f"reused validated {manifest_path} with {len(manifest['fixtures'])} fixtures")
        return
    parent = output.parent
    parent.mkdir(parents=True, exist_ok=True)
    if not os.access(parent, os.W_OK):
        raise RuntimeError(f"output parent is not writable: {parent}")
    usage = shutil.disk_usage(parent)
    retained = directory_bytes(arguments.data_root / "corpus") + directory_bytes(
        arguments.data_root / "results"
    )
    if retained + estimate > arguments.retained_byte_cap:
        raise RuntimeError(
            f"estimated retained bytes {retained + estimate} exceed cap "
            f"{arguments.retained_byte_cap}"
        )
    if usage.free - estimate < arguments.minimum_free_bytes:
        raise RuntimeError(
            f"free-space reserve would be violated: free={usage.free}, estimate={estimate}, reserve={arguments.minimum_free_bytes}"
        )
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=parent))
    try:
        records = []
        for size in sizes:
            for band_count in bands:
                for dtype in dtypes:
                    for entropy in entropies:
                        for compression in compressions:
                            for tile in tiles:
                                for planar in planars:
                                    stem = f"synthetic_{size}_{dtype}_c{band_count}_{entropy}_{compression.lower()}_tile{tile}_{planar.lower()}"
                                    for scene in range(arguments.scenes):
                                        path = temporary / f"{stem}_scene{scene:03d}.tif"
                                        print(f"generating {path}", flush=True)
                                        record = write_fixture(
                                            path,
                                            size,
                                            band_count,
                                            dtype,
                                            entropy,
                                            compression,
                                            tile,
                                            planar,
                                            scene,
                                            arguments.seed,
                                        )
                                        record["path"] = str(path.relative_to(temporary))
                                        records.append(record)
                                    if arguments.copy_stack:
                                        source = temporary / f"{stem}_scene000.tif"
                                        stack = temporary / f"{stem}_copies"
                                        stack.mkdir(exist_ok=True)
                                        for copy_index in range(arguments.copy_stack):
                                            destination = stack / f"scene_{copy_index:04d}.tif"
                                            shutil.copyfile(source, destination)
                                            records.append(
                                                {
                                                    "path": str(destination.relative_to(temporary)),
                                                    "bytes": destination.stat().st_size,
                                                    "sha256": digest(destination),
                                                    "byte_identical_copy_of": str(source.relative_to(temporary)),
                                                    "metadata": {
                                                        "width": size,
                                                        "height": size,
                                                        "bands": band_count,
                                                        "dtype": dtype,
                                                        "compression": compression.lower(),
                                                        "tile_width": tile,
                                                        "tile_height": tile,
                                                        "planar": planar.lower(),
                                                        "scene": 0,
                                                        "copy_index": copy_index,
                                                    },
                                                }
                                            )
        manifest = dry_run | {
            "status": "complete",
            "free_bytes_before": usage.free,
            "retained_bytes_before": retained,
            "actual_fixture_bytes": sum(record["bytes"] for record in records),
            "fixtures": records,
        }
        manifest_path = temporary / "MANIFEST.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        (temporary / "COMPLETE").write_text(
            json.dumps({"manifest_sha256": digest(manifest_path)}, sort_keys=True) + "\n"
        )
        for record in records:
            if digest(temporary / record["path"]) != record["sha256"]:
                raise RuntimeError(f"generated fixture validation failed: {record['path']}")
        os.replace(temporary, output)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(f"wrote {output / 'MANIFEST.json'} with {len(records)} generated fixtures")


if __name__ == "__main__":
    gdal.UseExceptions()
    main()
