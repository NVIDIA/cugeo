#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Opt-in native parser/read/write characterization of a local GeoTIFF corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import tempfile
from typing import Any

import numpy as np

import cugeo.raster


def _digest(path: pathlib.Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def _attempt(action: Any) -> dict[str, Any]:
    try:
        value = action()
        return {"ok": True, "detail": value}
    except Exception as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}


def _inspect(path: pathlib.Path) -> dict[str, Any]:
    result: dict[str, Any] = {"file": path.name}
    def parser() -> dict[str, Any]:
        with cugeo.raster.lowlevel.RasterSource(path) as source:
            info = source.info
            image = info["images"][0]
            return {
                "image_count": len(info["images"]),
                "bigtiff": info["bigtiff"],
                "byte_order": info["byte_order"],
                "compression": image["compression_name"],
                "predictor": image["predictor"],
                "bands": image["bands"],
                "host_read_supported": image["host_read_supported"],
            }
    result["parser"] = _attempt(parser)

    def portable_read() -> dict[str, Any]:
        with cugeo.raster.open(path) as dataset:
            image = dataset.metadata.images[0]
            if image.dtype.value == "unsupported":
                raise cugeo.raster.UnsupportedError("native facade cannot materialize this source sample type")
            sample = dataset.read(indexes=1 if image.bands == 1 else None,
                                  window=cugeo.raster.windows.Window(0, 0, 1, 1),
                                  out=np.empty((1, 1) if image.bands == 1 else (image.bands, 1, 1), dtype=image.dtype.value))
            return {"shape": list(sample.shape), "dtype": str(sample.dtype)}
    result["portable_read"] = _attempt(portable_read)

    def writer_preflight() -> dict[str, Any]:
        import numpy as np
        with cugeo.raster.open(path) as dataset:
            image = dataset.metadata.images[0]
            if image.dtype.value == "unsupported":
                raise cugeo.raster.UnsupportedError("native writer does not accept this source sample type")
            shape = (1, 1) if image.bands == 1 else (image.bands, 1, 1)
            sample = np.zeros(shape, dtype=image.dtype.value)
            profile = cugeo.raster.RasterWriteProfile(
                driver="GTiff", width=1, height=1, count=image.bands,
                dtype=image.dtype, colorinterp=("gray",) + ("undefined",) * (image.bands - 1),
            )
            with tempfile.TemporaryDirectory() as directory:
                output = pathlib.Path(directory) / "roundtrip.tif"
                with cugeo.raster.open(output, "w", profile=profile) as writer:
                    writer.write(sample, indexes=1 if image.bands == 1 else None)
                with cugeo.raster.open(output) as reopened:
                    actual = reopened.read(indexes=1 if image.bands == 1 else None, out=np.empty_like(sample))
                if not np.array_equal(actual, sample):
                    raise AssertionError("one-pixel writer roundtrip differs")
            return {"roundtrip": "exact", "dtype": image.dtype.value,
                    "bands": image.bands}
    result["writer_preflight"] = _attempt(writer_preflight)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=pathlib.Path, help="directory containing manifest.json and rasters/")
    parser.add_argument("--output", type=pathlib.Path, help="write JSON result to this path")
    args = parser.parse_args()
    manifest = json.loads((args.corpus / "manifest.json").read_text())
    if manifest.get("format") != "cugeo-geotiff-corpus" or not isinstance(manifest.get("files"), list):
        parser.error("expected cuGeo GeoTIFF corpus manifest with files list")
    records = []
    seen: set[str] = set()
    for source in manifest["files"]:
        filename = source.get("filename")
        if not isinstance(filename, str) or pathlib.Path(filename).name != filename or filename in seen:
            parser.error("manifest has an unsafe or repeated filename")
        seen.add(filename)
        path = args.corpus / "rasters" / filename
        expected_hash = source.get("sha256")
        expected_bytes = source.get("bytes")
        identity = _attempt(lambda: {
            "bytes": path.stat().st_size,
            "sha256": _digest(path),
        })
        if identity["ok"]:
            actual = identity["detail"]
            identity["ok"] = actual == {"bytes": expected_bytes, "sha256": expected_hash}
            if not identity["ok"]:
                identity["error"] = "manifest size or SHA-256 mismatch"
        records.append({"file": filename, "identity": identity})
    # Do not inspect any asset when the external corpus identity is incomplete.
    valid = bool(records) and all(record["identity"]["ok"] for record in records)
    if valid:
        for record in records:
            record.update(_inspect(args.corpus / "rasters" / record["file"]))
    result = {"corpus": str(args.corpus.resolve()), "manifest_format": "cugeo-geotiff-corpus",
              "identity_complete": valid, "files": records}
    rendered = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        print(rendered, end="")
    return 0 if valid else 2


if __name__ == "__main__":
    raise SystemExit(main())
