# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the complete compact SAFE fixtures and capture pinned Rasterio observations."""

from __future__ import annotations

from contextlib import chdir
from ctypes import CDLL, c_char_p
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import shutil
import struct
from tempfile import TemporaryDirectory
import warnings
import xml.etree.ElementTree as ET

import numpy as np
from osgeo import gdal
import rasterio
import rasterio._base
from rasterio.errors import NotGeoreferencedWarning
from rasterio.windows import Window

if __package__:
    from scripts import generate_sentinel2_safe_fixtures as safe_fixtures
else:
    import generate_sentinel2_safe_fixtures as safe_fixtures


REFERENCE = {
    "rasterio": "1.4.4",
    "rasterio_base_sha256": "3b1c2c0b194635b9a6cae68f43dfc0ba61ccb8251e743df4ef938dbc48e082b9",
    "gdal": "3.8.4",
    "sentinel2_driver_sha256": "26be50fb1c2eba5e859cee9086d2dc4f5cd5f180d3ce2d5a85728c463ba39fab",
    "codec": "JP2OpenJPEG",
}
VERSION = "15.2"
NAMESPACE = "https://psd-15.sentinel2.eo.esa.int/PSD"


@dataclass(frozen=True)
class Asset:
    kind: str
    resolution: int
    folder: str
    stem: str
    dtype: str = "uint16"
    components: int = 1

    @property
    def file(self):
        return f"{self.folder}/{self.stem}.jp2"


def dimensions(resolution):
    factor = resolution // 10
    return 384 // factor, 192 // factor


def assets(level):
    for band in safe_fixtures.BAND_NAMES:
        if band == "B10" and level == "2A":
            continue
        resolution = safe_fixtures.NATIVE_RESOLUTION.get(band, 20)
        if level == "1C":
            yield Asset(band, resolution, "IMG_DATA", f"{safe_fixtures.STEM}_{band}")
        else:
            yield Asset(band, resolution, f"IMG_DATA/R{resolution}m", f"{safe_fixtures.STEM}_{band}_{resolution}m")
    if level == "1C":
        yield Asset("TCI", 10, "IMG_DATA", f"{safe_fixtures.STEM}_TCI", "uint8", 3)
        return
    yield Asset("TCI", 10, "IMG_DATA/R10m", f"{safe_fixtures.STEM}_TCI_10m", "uint8", 3)
    for resolution in (20, 60):
        folder = f"IMG_DATA/R{resolution}m"
        yield Asset("B02", resolution, folder, f"{safe_fixtures.STEM}_B02_{resolution}m")
        for name in ("AOT", "WVP", "SCL"):
            dtype = "uint8" if name == "SCL" else "uint16"
            yield Asset(name, resolution, folder, f"{safe_fixtures.STEM}_{name}_{resolution}m", dtype)
        for name in ("CLD", "SNW"):
            yield Asset(name, resolution, "QI_DATA", f"MSK_{name}PRB_{resolution}m", "uint8")


def write_component(path, asset, seed):
    width, height = dimensions(asset.resolution)
    columns, rows = np.meshgrid(np.arange(width), np.arange(height))
    values = seed * 103 + rows * 29 + columns * 17 + rows * columns % 37
    if asset.kind == "SCL":
        values %= 12
    elif asset.kind in ("CLD", "SNW"):
        values %= 101
    elif asset.dtype == "uint8":
        values %= 239
    else:
        values %= 65000
    bands = [values]
    if asset.components == 3:
        bands += [(values + 57) % 251, (values + 83) % 253]
    expected = np.asarray(bands, dtype=asset.dtype)
    expected[:, 0, 0] = 0
    if asset.kind.startswith("B"):
        expected[:, 0, 1] = 65535
    tiles = (16, 16) if seed % 2 else (32, 16)
    driver = gdal.GetDriverByName("JP2OpenJPEG")
    memory = gdal.GetDriverByName("MEM").Create(
        "", width, height, asset.components, gdal.GDT_Byte if asset.dtype == "uint8" else gdal.GDT_UInt16,
    )
    for index, samples in enumerate(expected, 1):
        destination = memory.GetRasterBand(index)
        destination.WriteArray(samples)
        if asset.components == 3:
            destination.SetColorInterpretation((gdal.GCI_RedBand, gdal.GCI_GreenBand, gdal.GCI_BlueBand)[index - 1])
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = driver.CreateCopy(
        str(path), memory,
        options=["CODEC=JP2", "REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=1", "YCC=NO",
                 "GeoJP2=NO", "GMLJP2=NO", "@BLOCKSIZE_STRICT=YES",
                 f"BLOCKXSIZE={tiles[0]}", f"BLOCKYSIZE={tiles[1]}",
                 "CODEBLOCK_WIDTH=16", "CODEBLOCK_HEIGHT=16"],
    )
    encoded = destination = memory = None
    for auxiliary in path.parent.glob(f"{path.name}.aux.xml"):
        auxiliary.unlink()
    encoded_bytes = path.read_bytes()
    marker = encoded_bytes.index(b"\xff\x4f\xff\x51")
    *_, tile_width, tile_height = struct.unpack_from(">6I", encoded_bytes, marker + 8)
    if (tile_width, tile_height) != tiles:
        raise ValueError(f"Unexpected codestream tiles {(tile_width, tile_height)} for {path}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, driver=REFERENCE["codec"]) as source:
            raw = source.read()
    np.testing.assert_array_equal(raw, expected, strict=True)
    return raw, tiles


def write_product(output, level):
    safe = output / f"L{level}.SAFE"
    metadata = safe / f"MTD_MSIL{level}.xml"
    granule_name = f"L{level}_T19TCJ_A000001_{safe_fixtures.STAMP}"
    granule = safe / "GRANULE" / granule_name
    inventory = {}
    components = {}
    members = tuple(assets(level))
    granule.mkdir(parents=True, exist_ok=True)
    references = [
        asset.file.removeprefix("IMG_DATA/").removesuffix(".jp2")
        for asset in members if asset.folder.startswith("IMG_DATA")
    ]
    product_root = ET.Element(
        f"n1:Level-{level}_User_Product", {"xmlns:n1": f"{NAMESPACE}/User_Product_Level-{level}.xsd"},
    )
    safe_fixtures.schema_product(product_root, VERSION, level, references, safe_fixtures.BAND_NAMES)
    safe_fixtures.write_xml(metadata, product_root)
    tile_root = ET.Element(
        f"n1:Level-{level}_Tile_ID", {"xmlns:n1": f"{NAMESPACE}/S2_PDI_Level-{level}_Tile_Metadata.xsd"},
    )
    safe_fixtures.schema_tile(tile_root, VERSION, level, dimensions)
    quality = next(child for child in tile_root if child.tag == "n1:Quality_Indicators_Info")
    pixel_quality = quality.find("Pixel_Level_QI")
    for seed, asset in enumerate(members, 1):
        file = granule / asset.file
        raw, tiles = write_component(file, asset, seed)
        if asset.folder == "QI_DATA":
            xml = ET.SubElement(pixel_quality, "MASK_FILENAME", {"type": f"MSK_{asset.kind}PRB"})
            xml.text = (Path("GRANULE") / granule_name / asset.file).as_posix()
        key = (asset.resolution, asset.kind.replace("B0", "B"))
        if key in components or any(
            resolution == asset.resolution and np.array_equal(raw, previous)
            for (resolution, _), previous in components.items()
        ):
            raise ValueError(f"Source asset does not have a distinct identity and pixels: {file}")
        components[key] = raw
        inventory[file.relative_to(output).as_posix()] = {
            "sha256": safe_fixtures.sha256(file), "samples_sha256": sample_hash(raw),
            "dtype": asset.dtype, "shape": list(raw.shape), "tile": tiles,
        }
    safe_fixtures.write_xml(granule / "MTD_TL.xml", tile_root)
    return metadata, components, inventory


def sample_bytes(array):
    return np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("<")).tobytes()


def sample_hash(array):
    return hashlib.sha256(sample_bytes(array)).hexdigest()


def record_read(output, relative, actual, expected):
    np.testing.assert_array_equal(actual, expected, strict=True)
    path = output / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(sample_bytes(actual))
    return {"path": relative.as_posix(), "sha256": safe_fixtures.sha256(path), "shape": list(actual.shape)}


def capture_groups(output, metadata, components):
    with rasterio.open(metadata) as catalog:
        names = catalog.subdatasets
        if catalog.driver != "SENTINEL2" or catalog.count != 0 or len(names) != 4:
            raise ValueError(f"Expected a compact SAFE catalog with four groups: {metadata}")
        tags = catalog.tags(ns="SUBDATASETS")
    groups = []
    for name in names:
        driver, data = name.split(":", 1)
        source, selector, epsg = data.rsplit(":", 2)
        if Path(source) != metadata:
            raise ValueError(f"Subdataset points to unexpected metadata path: {source}")
        relative = metadata.relative_to(output).as_posix()
        with rasterio.open(name) as group:
            if group.driver != "SENTINEL2" or group.subdatasets:
                raise ValueError(f"Expected an ordinary SENTINEL2 raster: {name}")
            source_tags = [group.tags(index) for index in group.indexes]
            if selector == "TCI":
                expected = components[(10, "TCI")]
            else:
                resolution = int(selector.removesuffix("m"))
                expected = np.vstack([components[(resolution, band["BANDNAME"])] for band in source_tags]).astype("<u2")
            folder = Path("PIXELS") / metadata.parent.stem / selector
            window = Window(15, 7, 20, 10)
            r, c = window.toslices()
            indexes = [group.count, 1, group.count]
            values = record_read(output, folder / "full.raw", group.read(), expected)
            chunk = record_read(output, folder / "window.raw", group.read(window=window), expected[:, r, c])
            selected = record_read(output, folder / "selected.raw", group.read(indexes, window=window),
                                   expected[np.asarray(indexes) - 1, r, c])
            groups.append({
                "name": f"{driver}:{relative}:{selector}:{epsg}",
                "description": tags[f"SUBDATASET_{len(groups) + 1}_DESC"],
                "selector": selector,
                "epsg": group.crs.to_epsg(),
                "transform": list(group.transform.to_gdal()),
                "size": [group.width, group.height],
                "indexes": list(group.indexes),
                "dtypes": list(group.dtypes),
                "descriptions": list(group.descriptions),
                "colorinterp": [color.name for color in group.colorinterp],
                "tags": group.tags(),
                "band_tags": source_tags,
                "nodatavals": list(group.nodatavals),
                "scales": list(group.scales),
                "offsets": list(group.offsets),
                "window": [15, 7, 20, 10],
                "selection": indexes,
                "samples": {"full": values, "window": chunk, "selected": selected},
            })
    return groups


def open_outcome(path):
    try:
        with rasterio.open(path):
            return "opened"
    except rasterio.errors.RasterioIOError:
        return "RasterioIOError"


def capture_path_probes(metadata, components):
    directory = metadata.parent
    with TemporaryDirectory() as scratch:
        temporary = Path(scratch)
        renamed = temporary / f"{directory.stem} space:colon.SAFE"
        shutil.copytree(directory, renamed)
        absolute = renamed / metadata.name
        relative = absolute.relative_to(temporary)
        with chdir(temporary):
            with rasterio.open(absolute) as catalog:
                absolute_names = catalog.subdatasets
            with rasterio.open(relative) as catalog:
                relative_names = catalog.subdatasets
            if len(relative_names) != 4 or [
                name.replace(str(temporary) + "/", "", 1) for name in absolute_names
            ] != relative_names:
                raise ValueError("Rasterio relative and absolute SAFE selectors disagree")
            with rasterio.open(relative_names[0]) as group:
                tags = [group.tags(index)["BANDNAME"] for index in group.indexes]
                blue = tags.index("B2") + 1
                red = tags.index("B4") + 1
                np.testing.assert_array_equal(group.read(blue), components[(10, "B2")][0], strict=True)
            probes = {
                "directory": open_outcome(renamed),
                "relative_xml_selectors": relative_names,
                "integer_prefix_selector": open_outcome(relative_names[0].replace(":10m:", ":10metres:", 1)),
            }
            stem = f"{safe_fixtures.STEM}_B02.jp2" if directory.stem == "L1C" else f"{safe_fixtures.STEM}_B02_10m.jp2"
            missing, = renamed.rglob(stem)
            missing.unlink()
            with rasterio.open(relative_names[0]) as group:
                selected_missing = group.read(blue)
                selected_present = group.read(red)
            if np.any(selected_missing):
                raise ValueError("Missing selected GDAL SAFE source no longer returns zero samples")
            np.testing.assert_array_equal(selected_present, components[(10, "B4")][0], strict=True)
            probes["missing_blue_source"] = {
                "missing_selected": {"index": blue, "samples_sha256": sample_hash(selected_missing)},
                "missing_unselected": {"index": red, "samples_sha256": sample_hash(selected_present)},
            }
            absolute.write_text("<broken", encoding="utf-8")
            probes["malformed_product_xml"] = open_outcome(relative)
    return probes


def write_manifest(output, target, products):
    def from_source(path):
        return safe_fixtures.record(path, target, "text/x-python")

    generator = from_source(safe_fixtures.ROOT / "scripts/generate_sentinel2_safe_fixtures.py")
    capture = from_source(Path(__file__).resolve())
    oracle = safe_fixtures.record(output / "ORACLE.json", output, "application/json")
    license_record = safe_fixtures.record(safe_fixtures.ROOT / "LICENSE", target, "text/plain")
    fixtures = []
    for product in products:
        metadata = output / product["product"]
        tile, = metadata.parent.glob("GRANULE/*/MTD_TL.xml")
        product_record = safe_fixtures.record(metadata, output, "application/xml")
        assets = [safe_fixtures.record(output / path, output, "image/jp2") for path in product["source_assets"]]
        for group in product["groups"]:
            width, height = group["size"]
            dtype, = set(group["dtypes"])
            samples = {
                mode: safe_fixtures.record(output / item["path"], output, "application/octet-stream")
                for mode, item in group["samples"].items()
            }
            fixtures.append({
                "id": f"sentinel2-safe-l{product['level'].lower()}-{group['selector'].lower()}",
                "artifact": product_record,
                "source": {
                    "id": "sentinel2-synthetic-grouped-safe",
                    "file": product_record,
                    "provenance": {
                        "kind": "first-party", "origin": "scripts/generate_sentinel2_safe_fixtures.py",
                        "revision": "2026-11-20", "retrieved_on": "2026-11-20",
                        "description": "Synthetic compact SAFE metadata and independently distinguishable samples.",
                    },
                    "license": {
                        "name": "Apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0",
                        "record": license_record, "redistribution": "allowed-with-notice",
                        "required_notice": "Licensed under the Apache License, Version 2.0.",
                    },
                },
                "recipe": {
                    "kind": "generation", "id": "sentinel2-safe-subdatasets",
                    "version": "1.0.0", "seed": 0,
                    "tool": {"name": "GDAL JP2OpenJPEG", "version": REFERENCE["gdal"]},
                    "command": ["python", "-m", "scripts.generate_sentinel2_safe_fixtures", "--subdatasets",
                                "--reference-sources", "rasterio/_base.pyx", "frmts/sentinel2/sentinel2dataset.cpp"],
                    "options": {"psd": VERSION, "selector": group["selector"]},
                    "inputs": [generator, capture, oracle, safe_fixtures.record(tile, output, "application/xml"),
                               *assets, samples["window"], samples["selected"]],
                },
                "structure": {
                    "format_family": "sentinel2", "container": "safe",
                    "width": width, "height": height, "components": len(group["indexes"]),
                    "dtype": dtype, "sample_bits": np.dtype(dtype).itemsize * 8,
                    "byte_order": "little-endian", "interleave": "band", "organization": "subdataset",
                    "block": None, "compression": "jpeg2000-reversible", "predictor": "none",
                    "levels": 1, "source_window": [0, 0, width, height],
                    "metadata": {"epsg": group["epsg"], "transform": group["transform"]},
                },
                "oracle": {
                    "producer": {"name": "Rasterio", "version": REFERENCE["rasterio"]},
                    "driver": {"required": "SENTINEL2", "observed": "SENTINEL2"},
                    "options": {"gdal": REFERENCE["gdal"], "layout": "CHW"},
                    "pixels": samples["full"], "status": None, "expected_error": None,
                },
                "expectation": {
                    "support_classification": "required", "outcome": "success",
                    "failure_phase": None, "destination_mutation": "expected-output",
                },
            })
    (output / "SOURCE_MANIFEST.json").write_text(
        json.dumps({
            "$schema": safe_fixtures.SCHEMA, "manifest_type": "curaster-fixture-oracle-manifest",
            "schema_version": 1, "fixtures": fixtures,
        }, indent=2) + "\n",
        encoding="utf-8",
    )


def write_capture(output, target):
    gdal.UseExceptions()
    if (rasterio.__version__, rasterio.__gdal_version__, gdal.VersionInfo("RELEASE_NAME")) != (
        REFERENCE["rasterio"], REFERENCE["gdal"], REFERENCE["gdal"],
    ):
        raise ValueError("The SAFE oracle requires Rasterio 1.4.4 linked to GDAL 3.8.4")
    products = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        for level in ("1C", "2A"):
            metadata, components, inventory = write_product(output, level)
            products.append({
                "level": level,
                "source_assets": inventory,
                "product": metadata.relative_to(output).as_posix(),
                "groups": capture_groups(output, metadata, components),
                "path_probes": capture_path_probes(metadata, components),
            })
    (output / "ORACLE.json").write_text(
        json.dumps({
            "reference": reference_build(),
            "products": products,
        }, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    write_manifest(output, target, products)


def reference_build():
    library = CDLL(rasterio._base.__file__)
    library.GDALVersionInfo.argtypes = [c_char_p]
    library.GDALVersionInfo.restype = c_char_p
    library.opj_version.argtypes = []
    library.opj_version.restype = c_char_p
    build = gdal.VersionInfo("BUILD_INFO")
    if library.GDALVersionInfo(b"BUILD_INFO").decode() != build:
        raise ValueError("Rasterio and GDAL Python bindings use different GDAL builds")
    return {**REFERENCE, "gdal_build": build.splitlines(), "openjpeg": library.opj_version().decode()}


def generate_subdatasets(output, reference_sources, *, check=False):
    source_hashes = (REFERENCE["rasterio_base_sha256"], REFERENCE["sentinel2_driver_sha256"])
    for source, expected in zip(reference_sources, source_hashes, strict=True):
        if safe_fixtures.sha256(source) != expected:
            raise ValueError(f"Unexpected SHA-256 for pinned reference source {source}")
    output = output.resolve()
    if not check:
        write_capture(output, output)
        return
    with TemporaryDirectory() as directory:
        regenerated = Path(directory)
        write_capture(regenerated, output)
        def files(root):
            return {path.relative_to(root): safe_fixtures.sha256(path) for path in root.rglob("*") if path.is_file()}
        expected = files(output)
        actual = files(regenerated)
        if expected != actual:
            changed = sorted(path.as_posix() for path in expected.keys() | actual.keys()
                             if expected.get(path) != actual.get(path))
            raise ValueError(f"SAFE subdataset oracle differs from the live reference: {', '.join(changed)}")
    print("Verified eight SAFE subdatasets against pinned Rasterio and GDAL")
