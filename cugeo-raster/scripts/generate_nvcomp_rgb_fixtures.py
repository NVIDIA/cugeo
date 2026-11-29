#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate and verify first-party raw UInt8 RGB Deflate TIFF qualification inputs."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import struct
import tempfile
from pathlib import Path

import numpy as np
from osgeo import gdal

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "tests/data/nvcomp_rgb"
GDAL_RELEASE = "3.8.4"
BASE = (83, 71)
TOUCHED_TILE = 1
TOUCHED_WINDOW = [16, 0, 8, 8]
CASES = {
    "deflate_rgb_p1": (83, 71, 16, 32, 1, False),
    "deflate_rgb_p2": (83, 71, 16, 32, 2, False),
    "deflate_rgb_p2_bigtiff": (83, 71, 16, 32, 2, True),
    "deflate_rgb_p2_overview_crossing": (264, 132, 128, 128, 2, False),
    "deflate_rgb_p2_sparse": (83, 71, 16, 32, 2, False),
}
WINDOWS = {
    "odd": [5, 3, 41, 29], "edge": [64, 48, 19, 23],
    "crossing": [15, 5, 5, 7],
}


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sample(width: int, height: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.uint32)
    return np.stack(((13*x + 29*y + x*y + 255) % 256,
                     (47*x + 7*y + 3*x*y + 1) % 256,
                     (5*x + 53*y + 11*x*y) % 256), axis=-1).astype(np.uint8)


def ifds(path: Path):
    data = path.read_bytes()
    if data[:2] not in (b"II", b"MM"):
        raise ValueError("not a TIFF")
    endian = "<" if data[:2] == b"II" else ">"
    magic = struct.unpack_from(endian + "H", data, 2)[0]
    big = magic == 43
    if magic not in (42, 43):
        raise ValueError("bad TIFF magic")
    offset = struct.unpack_from(endian + ("Q" if big else "I"), data, 8 if big else 4)[0]
    images = []
    while offset:
        count = struct.unpack_from(endian + ("Q" if big else "H"), data, offset)[0]
        start = offset + (8 if big else 2)
        stride = 20 if big else 12
        tags = {}
        for i in range(count):
            at = start + i * stride
            tag, kind = struct.unpack_from(endian + "HH", data, at)
            n = struct.unpack_from(endian + ("Q" if big else "I"), data, at + 4)[0]
            size, fmt = {1: (1, "B"), 2: (1, "s"), 3: (2, "H"), 4: (4, "I"),
                         5: (8, "II"), 11: (4, "f"), 12: (8, "d"), 16: (8, "Q")}.get(kind, (0, ""))
            if not size:
                raise ValueError(f"unknown TIFF field type {kind} for tag {tag}")
            slot = at + (12 if big else 8)
            raw = data[slot:slot + (8 if big else 4)]
            if n * size > len(raw):
                pos = struct.unpack_from(endian + ("Q" if big else "I"), data, slot)[0]
                raw = data[pos:pos + n*size]
            else:
                raw = raw[:n*size]
            if kind == 2:
                value = raw.rstrip(b"\0").decode("ascii")
            elif kind == 5:
                value = [a/b for a, b in struct.iter_unpack(endian + fmt, raw)]
            else:
                value = list(struct.unpack(endian + str(n) + fmt, raw))
            tags[str(tag)] = value
        images.append(tags)
        offset = struct.unpack_from(endian + ("Q" if big else "I"), data, start + count*stride)[0]
    return images


def rewrite_tag(path: Path, tag: int, value: int) -> None:
    data = bytearray(path.read_bytes())
    if data[:4] != b"II*\0":
        raise ValueError("tag rewrite requires classic little-endian TIFF")
    offset = struct.unpack_from("<I", data, 4)[0]
    for i in range(struct.unpack_from("<H", data, offset)[0]):
        at = offset + 2 + i*12
        number, kind, count = struct.unpack_from("<HHI", data, at)
        if number == tag:
            if kind != 3 or count != 1:
                raise ValueError("unexpected tag encoding")
            struct.pack_into("<H", data, at + 8, value)
            path.write_bytes(data)
            return
    raise ValueError(f"missing tag {tag}")


def append_orientation(path: Path) -> None:
    data = bytearray(path.read_bytes())
    offset = struct.unpack_from("<I", data, 4)[0]
    count = struct.unpack_from("<H", data, offset)[0]
    entries = [data[offset+2+i*12:offset+14+i*12] for i in range(count)]
    if any(struct.unpack_from("<H", entry)[0] == 274 for entry in entries):
        raise ValueError("Orientation tag already exists")
    entries.append(struct.pack("<HHIHH", 274, 3, 1, 2, 0))
    entries.sort(key=lambda entry: struct.unpack_from("<H", entry)[0])
    data.extend(bytes(len(data) % 2))
    struct.pack_into("<I", data, 4, len(data))
    data.extend(struct.pack("<H", len(entries)) + b"".join(entries) + struct.pack("<I", 0))
    path.write_bytes(data)


def tile_entry(path: Path, tag: int, index: int) -> tuple[bytearray, int, int, str]:
    data = bytearray(path.read_bytes())
    offset = struct.unpack_from("<I", data, 4)[0]
    for i in range(struct.unpack_from("<H", data, offset)[0]):
        at = offset + 2 + i*12
        number, kind, count, slot = struct.unpack_from("<HHII", data, at)
        if number == tag:
            size, fmt = {3: (2, "H"), 4: (4, "I")}[kind]
            pos = at + 8 if count*size <= 4 else slot + index*size
            return data, pos, struct.unpack_from("<" + fmt, data, pos)[0], fmt
    raise ValueError(f"missing tile tag {tag}")


def mutate_tile(source: Path, target: Path, mode: str, tile_index: int) -> None:
    target.write_bytes(source.read_bytes())
    data, offset_at, offset, offset_fmt = tile_entry(target, 324, tile_index)
    _, count_at, count, count_fmt = tile_entry(target, 325, tile_index)
    if mode == "sparse":
        struct.pack_into("<" + offset_fmt, data, offset_at, 0)
        struct.pack_into("<" + count_fmt, data, count_at, 0)
    elif mode == "header":
        data[offset] = 0
    elif mode == "codec":
        data[offset+2:offset+count-4] = bytes(count-6)
    elif mode == "size":
        import zlib
        stream = zlib.compress(bytes(16*32*3-1))
        if len(stream) > count:
            raise ValueError("replacement stream too long")
        data[offset:offset+len(stream)] = stream
        struct.pack_into("<" + count_fmt, data, count_at, len(stream))
    elif mode == "adler":
        data[offset+count-1] ^= 1
    elif mode == "short":
        struct.pack_into("<" + count_fmt, data, count_at, 5)
    else:
        raise ValueError(mode)
    target.write_bytes(data)


def read_bip(bands, window=None) -> bytes:
    arrays = [band.ReadAsArray(*(window or ())) for band in bands]
    if any(value is None for value in arrays):
        raise RuntimeError("GDAL read failed")
    return np.stack(arrays, axis=-1).astype(np.uint8, copy=False).tobytes()


def metadata(bands):
    return {"color_interpretation": [gdal.GetColorInterpretationName(b.GetColorInterpretation()) for b in bands],
            "nodata": [b.GetNoDataValue() for b in bands],
            "scale": [b.GetScale() for b in bands],
            "offset": [b.GetOffset() for b in bands]}


def generate(output: Path) -> None:
    gdal.UseExceptions()
    version = gdal.VersionInfo("--version")
    driver = gdal.GetDriverByName("GTiff")
    if driver is None or gdal.VersionInfo("RELEASE_NAME") != GDAL_RELEASE:
        raise RuntimeError(f"requires GDAL {GDAL_RELEASE} GTiff: {version}")
    libtiff = (driver.GetMetadataItem("LIBTIFF") or "").splitlines()[0]
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"schema_version": 1, "producer": {"gdal": version, "libtiff": libtiff,
                "numpy": np.__version__, "generator_sha256": digest(Path(__file__).read_bytes())},
                "source": {"kind": "first-party", "origin": "scripts/generate_nvcomp_rgb_fixtures.py",
                           "license": {"name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
                                       "record": "../../../LICENSE", "sha256": digest((ROOT / "LICENSE").read_bytes())},
                           "seed": 0,
                           "formula": ["(13*x+29*y+x*y+255)%256", "(47*x+7*y+3*x*y+1)%256", "(5*x+53*y+11*x*y)%256"]},
                "fixtures": {}, "files": {}}
    for name, (width, height, tw, th, predictor, big) in CASES.items():
        path = output / f"{name}.tif"
        options = ["COMPRESS=DEFLATE", f"PREDICTOR={predictor}", "PHOTOMETRIC=RGB",
                   "INTERLEAVE=PIXEL", "ENDIANNESS=LITTLE", f"BIGTIFF={'YES' if big else 'NO'}",
                   "TILED=YES", f"BLOCKXSIZE={tw}", f"BLOCKYSIZE={th}", "NUM_THREADS=1"]
        dataset = driver.Create(str(path), width, height, 3, gdal.GDT_Byte, options)
        if dataset is None:
            raise RuntimeError(name)
        source = sample(width, height)
        for i in range(3):
            band = dataset.GetRasterBand(i+1)
            band.WriteArray(source[:, :, i])
            band.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[i])
            band.SetNoDataValue(0)
            band.SetScale((0.5, 1.25, 2.5)[i])
            band.SetOffset((10, -3, 100)[i])
        dataset.SetGeoTransform((12.5, 2, 0, 55.5, 0, -2))
        dataset.SetProjection('LOCAL_CS["fixture"]')
        dataset.SetMetadataItem("AREA_OR_POINT", "Area")
        if name == "deflate_rgb_p2_overview_crossing":
            dataset.BuildOverviews("NEAREST", [2])
        dataset.FlushCache()
        dataset = None
        if name == "deflate_rgb_p2_sparse":
            mutate_tile(path, path, "sparse", TOUCHED_TILE)
        dataset = gdal.Open(str(path))
        if dataset is None:
            raise RuntimeError(f"GDAL cannot reopen {path}")
        bands = [dataset.GetRasterBand(i) for i in (1, 2, 3)]
        if name == "deflate_rgb_p2_sparse":
            expected = source.copy()
            expected[:32, 16:32, :] = 0
            decoded = np.stack([band.ReadAsArray() for band in bands], axis=-1)
            if not np.array_equal(decoded, expected):
                raise RuntimeError("sparse GDAL samples differ from analytic input")
        images = []
        for image_index in range(1 + bands[0].GetOverviewCount()):
            selected = bands if image_index == 0 else [b.GetOverview(image_index-1) for b in bands]
            iw, ih = selected[0].XSize, selected[0].YSize
            windows = {"full": [0, 0, iw, ih], "odd": [5, 3, min(41, iw-5), min(29, ih-3)],
                       "edge": [max(0, iw-19), max(0, ih-23), min(19, iw), min(23, ih)],
                       "crossing": [127, 5, 5, 7] if iw > 128 else WINDOWS["crossing"]}
            if name == "deflate_rgb_p2_sparse" and image_index == 0:
                windows = {"disjoint": [0, 0, 8, 8], "touched": TOUCHED_WINDOW}
            selections = {}
            for label, window in windows.items():
                if label == "touched":
                    selections[label] = {"window": window, "native": {"global_code": 2, "class": "unsupported", "output": "untouched"}}
                    continue
                raw = read_bip(selected, window)
                raw_path = output / f"{name}_i{image_index}_{label}.u8"
                raw_path.write_bytes(raw)
                selections[label] = {"window": window, "raw": raw_path.name,
                                     "sha256": digest(raw), "layout": "uint8 BIP RGB",
                                     "native_request_status": 0}
                if image_index == 0:
                    x, y, w, h = window
                    if raw != source[y:y+h, x:x+w].tobytes():
                        raise RuntimeError(f"analytic/GDAL mismatch: {name}/{label}")
            images.append({"index": image_index, "dimensions": [iw, ih, 3],
                           "metadata": metadata(selected), "selections": selections})
        tags = ifds(path)
        manifest["fixtures"][name] = {"artifact": path.name, "classification": "positive",
            "options": options,
            "container": "bigtiff" if big else "classic-tiff", "byte_order": path.read_bytes()[:2].decode("ascii"), "images": images,
            "actual_ifd_tags": tags, "base_transform": list(dataset.GetGeoTransform()),
            "base_crs": dataset.GetProjection(), "area_or_point": dataset.GetMetadataItem("AREA_OR_POINT")}
        if name == "deflate_rgb_p2_sparse":
            manifest["fixtures"][name]["sparse"] = {"tile_index": TOUCHED_TILE, "offset": 0, "count": 0,
                "scope": "touched tiles only"}
        dataset = None
        source_path = output / f"{name}.source.u8"
        source_path.write_bytes(source.tobytes())
        manifest["fixtures"][name]["analytic_source"] = source_path.name
    source = output / "deflate_rgb_p2.tif"
    for name in ("deflate32946_rgb_p2", "orientation2_rgb_p2"):
        path = output / f"{name}.tif"
        path.write_bytes(source.read_bytes())
        if name.startswith("orientation"):
            append_orientation(path)
        else:
            rewrite_tag(path, 259, 32946)
        manifest["fixtures"][name] = {"artifact": path.name, "derived_from": source.name,
            "classification": "positive" if name.startswith("deflate32946") else "capability-gap",
            "byte_order": "II",
            "actual_ifd_tags": ifds(path)}
        if name.startswith("deflate32946"):
            dataset = gdal.Open(str(path))
            selected = [dataset.GetRasterBand(i) for i in (1, 2, 3)]
            original = manifest["fixtures"]["deflate_rgb_p2"]
            for item in original["images"][0]["selections"].values():
                if digest(read_bip(selected, item["window"])) != item["sha256"]:
                    raise RuntimeError("Compression 32946 GDAL pixel mismatch")
            manifest["fixtures"][name]["images"] = original["images"]
            manifest["fixtures"][name]["analytic_source"] = original["analytic_source"]
            manifest["fixtures"][name]["base_transform"] = list(dataset.GetGeoTransform())
            manifest["fixtures"][name]["base_crs"] = dataset.GetProjection()
            manifest["fixtures"][name]["area_or_point"] = dataset.GetMetadataItem("AREA_OR_POINT")
            dataset = None
    gaps = {
        "big_endian": (3, gdal.GDT_Byte, ["ENDIANNESS=BIG", "TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PHOTOMETRIC=RGB", "PREDICTOR=2"]),
        "strips": (3, gdal.GDT_Byte, ["TILED=NO", "PHOTOMETRIC=RGB", "PREDICTOR=2"]),
        "separate": (3, gdal.GDT_Byte, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "INTERLEAVE=BAND", "PHOTOMETRIC=RGB", "PREDICTOR=2"]),
        "c1": (1, gdal.GDT_Byte, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PREDICTOR=2"]),
        "c4": (4, gdal.GDT_Byte, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PHOTOMETRIC=RGB", "PREDICTOR=2"]),
        "non_rgb": (3, gdal.GDT_Byte, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PHOTOMETRIC=CIELAB", "PREDICTOR=2"]),
        "extra_samples": (4, gdal.GDT_Byte, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PHOTOMETRIC=RGB", "ALPHA=YES", "PREDICTOR=2"]),
        "predictor3": (3, gdal.GDT_Float32, ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=32", "PHOTOMETRIC=RGB", "PREDICTOR=3"]),
    }
    for label, (count, dtype, options) in gaps.items():
        path = output / f"gap_{label}.tif"
        create_options = ["COMPRESS=DEFLATE", "BIGTIFF=NO", "NUM_THREADS=1", *options]
        dataset = driver.Create(str(path), *BASE, count, dtype, create_options)
        if dataset is None:
            raise RuntimeError(f"GDAL rejected gap recipe: {label}")
        values = sample(*BASE)
        for i in range(count):
            array = values[:, :, i % 3].astype(np.float32) if dtype == gdal.GDT_Float32 else values[:, :, i % 3]
            dataset.GetRasterBand(i+1).WriteArray(array)
        dataset = None
        reopened = gdal.Open(str(path))
        tags = ifds(path)
        if reopened is None or (reopened.RasterCount != count and label != "non_rgb"):
            raise RuntimeError(f"GDAL could not reopen gap: {label}")
        if label == "non_rgb" and (tags[0]["262"] != [8] or tags[0]["277"] != [3]
                                    or "338" in tags[0] or reopened.RasterCount < 3):
            raise RuntimeError("CIELAB TIFF does not isolate the photometric gap")
        bands = [reopened.GetRasterBand(i+1) for i in range(reopened.RasterCount)]
        if any(b.ReadAsArray() is None for b in bands):
            raise RuntimeError(f"GDAL could not read gap: {label}")
        manifest["fixtures"][path.stem] = {"artifact": path.name, "classification": "capability-gap",
            "reason": label, "options": create_options, "byte_order": path.read_bytes()[:2].decode("ascii"),
            "actual_ifd_tags": tags,
            "gdal": {"category": "success", "driver": "GTiff"}}
        reopened = None
    u16_path = ROOT / "tests/data/nvtiff_c1/deflate_tile16_p2.tif"
    u16_dataset = gdal.Open(str(u16_path))
    mixed_window = [5, 3, 41, 29]
    u16_bytes = u16_dataset.GetRasterBand(1).ReadAsArray(*mixed_window).astype("<u2").tobytes()
    u16_raw = output / "mixed_u16_destination.u16"
    u16_raw.write_bytes(u16_bytes)
    rgb_selection = manifest["fixtures"]["deflate_rgb_p2"]["images"][0]["selections"]["odd"]
    manifest["mixed_batch"] = [
        {"artifact": "../nvtiff_c1/deflate_tile16_p2.tif", "source_sha256": digest(u16_path.read_bytes()),
         "image_index": 0, "window": mixed_window, "raw": u16_raw.name, "sha256": digest(u16_bytes),
         "dtype": "uint16", "bands": 1, "layout": "little-endian row-major"},
        {"artifact": "deflate_rgb_p2.tif", "image_index": 0, "window": rgb_selection["window"],
         "raw": rgb_selection["raw"], "sha256": rgb_selection["sha256"],
         "dtype": "uint8", "bands": 3, "layout": "BIP RGB"},
    ]
    for mode, status in (("header", 1), ("codec", 2), ("size", 3), ("adler", 4), ("short", 5)):
        path = output / f"deflate_rgb_p2_corrupt_{mode}.tif"
        mutate_tile(source, path, mode, TOUCHED_TILE)
        gdal.ErrorReset()
        corrupt_dataset = gdal.Open(str(path))
        try:
            read_bip([corrupt_dataset.GetRasterBand(i) for i in (1, 2, 3)], TOUCHED_WINDOW)
        except RuntimeError:
            pass
        error = {"category": gdal.GetLastErrorType(), "code": gdal.GetLastErrorNo()}
        if error["category"] != gdal.CE_Failure:
            raise RuntimeError(f"GDAL accepted corrupt tile: {mode}")
        manifest["fixtures"][path.stem] = {"artifact": path.name, "derived_from": source.name,
            "classification": "corrupt", "tile_index": TOUCHED_TILE, "window": TOUCHED_WINDOW,
            "byte_order": "II",
            "actual_ifd_tags": ifds(path), "native_request_status": status, "gdal_failure": error}
    for path in sorted(output.iterdir()):
        if path.is_file() and path.name not in ("SOURCE_MANIFEST.json", "README.md"):
            manifest["files"][path.name] = digest(path.read_bytes())
    (output / "SOURCE_MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def semantic_manifest(value: dict) -> dict:
    result = copy.deepcopy(value)
    result["producer"].pop("libtiff", None)
    result["producer"].pop("numpy", None)
    result["files"] = sorted(result["files"])
    for fixture in result["fixtures"].values():
        for tags in fixture["actual_ifd_tags"]:
            for tag in ("273", "279", "324", "325"):
                if tag in tags:
                    values = tags[tag]
                    tags[tag] = {"entries": len(values), "zero_entries":
                                 [index for index, item in enumerate(values) if item == 0]}
    return result


def check(output: Path) -> None:
    gdal.UseExceptions()
    manifest = json.loads((output / "SOURCE_MANIFEST.json").read_text())
    if not manifest.get("fixtures") or not manifest.get("files"):
        raise RuntimeError("empty fixture manifest")
    for fixture in manifest["fixtures"].values():
        path = output / fixture["artifact"]
        header = path.read_bytes()[:4]
        if fixture["byte_order"] != header[:2].decode("ascii"):
            raise RuntimeError(f"TIFF byte order differs: {path.name}")
        if "container" in fixture:
            magic = struct.unpack_from("<H" if header[:2] == b"II" else ">H", header, 2)[0]
            if (magic == 43) != (fixture["container"] == "bigtiff"):
                raise RuntimeError(f"TIFF container differs: {path.name}")
        if fixture.get("classification") != "positive":
            if ifds(path) != fixture["actual_ifd_tags"]:
                raise RuntimeError(f"TIFF tags differ: {path.name}")
            dataset = gdal.Open(str(path))
            if fixture["classification"] == "corrupt":
                gdal.ErrorReset()
                try:
                    read_bip([dataset.GetRasterBand(i) for i in (1, 2, 3)], fixture["window"])
                except RuntimeError:
                    pass
                observed = {"category": gdal.GetLastErrorType(), "code": gdal.GetLastErrorNo()}
                if observed != fixture["gdal_failure"]:
                    raise RuntimeError(f"GDAL corrupt classification differs: {path.name}")
            elif any(dataset.GetRasterBand(i+1).ReadAsArray() is None
                     for i in range(dataset.RasterCount)):
                raise RuntimeError(f"GDAL could not read capability gap: {path.name}")
            continue
        dataset = gdal.Open(str(path))
        for image in fixture["images"]:
            bands = [dataset.GetRasterBand(i) for i in (1, 2, 3)]
            if image["index"]:
                bands = [band.GetOverview(image["index"] - 1) for band in bands]
            if metadata(bands) != image["metadata"]:
                raise RuntimeError(f"metadata differs: {path.name}/{image['index']}")
            for selection in image["selections"].values():
                if "raw" in selection:
                    actual = read_bip(bands, selection["window"])
                    if actual != (output / selection["raw"]).read_bytes() or digest(actual) != selection["sha256"]:
                        raise RuntimeError(f"pixel oracle differs: {path.name}/{image['index']}")
        if "sparse" in fixture:
            width, height, _ = fixture["images"][0]["dimensions"]
            analytic = np.frombuffer((output / fixture["analytic_source"]).read_bytes(), dtype=np.uint8)
            analytic = analytic.reshape(height, width, 3).copy()
            tags = fixture["actual_ifd_tags"][0]
            tile_width, tile_height = tags["322"][0], tags["323"][0]
            columns = (width + tile_width - 1) // tile_width
            index = fixture["sparse"]["tile_index"]
            x, y = index % columns * tile_width, index // columns * tile_height
            analytic[y:y+tile_height, x:x+tile_width] = 0
            decoded = np.stack([dataset.GetRasterBand(i).ReadAsArray() for i in (1, 2, 3)], axis=-1)
            if not np.array_equal(decoded, analytic):
                raise RuntimeError(f"sparse pixel oracle differs: {path.name}")
        if ifds(path) != fixture["actual_ifd_tags"]:
            raise RuntimeError(f"TIFF tags differ: {path.name}")
    for name, expected_hash in manifest["files"].items():
        if digest((output / name).read_bytes()) != expected_hash:
            raise RuntimeError(f"artifact hash differs: {name}")
    with tempfile.TemporaryDirectory() as temporary:
        expected = Path(temporary)
        generate(expected)
        names = {p.name for p in expected.iterdir() if p.is_file()}
        observed = {p.name for p in output.iterdir() if p.is_file() and p.name != "README.md"} if output.is_dir() else set()
        if not names or names != observed:
            raise RuntimeError(f"fixture set differs: missing={sorted(names-observed)}, extra={sorted(observed-names)}")
        generated_manifest = json.loads((expected / "SOURCE_MANIFEST.json").read_text())
        if semantic_manifest(manifest) != semantic_manifest(generated_manifest):
            raise RuntimeError("fixture manifest semantics differ")
        for name in sorted(names):
            if name != "SOURCE_MANIFEST.json" and not name.endswith(".tif") and (expected / name).read_bytes() != (output / name).read_bytes():
                raise RuntimeError(f"fixture differs: {name}")
    print(f"checked {len(names)} fixture files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    (check if args.check else generate)(args.output.resolve())
