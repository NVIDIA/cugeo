# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate/check ordinary metadata with GDAL 3.8.4 and Rasterio 1.4.4.

Run in the raster uv project with isolated --gdal-python and --rasterio-python
interpreters. Rasterio must link GDAL 3.10.3; it is the Python presentation
reference, separately from the native fixture producer. No reference is imported
by production code or the fixture reader.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import subprocess
import struct
import sys
import tempfile
import warnings

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "tests/data/dataset_properties"
PATH = DATA / "reference.json"
JP2 = ["geojp2_u8_c1.jp2", "geojp2_u16_c3.jp2", "raw_u8_c1.j2k", "raw_u8_c4_tiled.j2k"]


def cases():
    return [
        {"name": "absent", "dtype": "UInt16"},
        {"name": "identity", "dtype": "UInt16", "transform": [0, 1, 0, 0, 0, 1]},
        {"name": "crs_only", "dtype": "UInt16", "epsg": 4326},
        {"name": "flipped", "dtype": "UInt16", "transform": [10, -2, 0, 20, 0, 3]},
        {"name": "rotated_rgb", "dtype": "UInt16", "width": 19, "height": 17, "count": 3,
         "transform": [100, 2, .5, 200, -.25, -3], "epsg": 32631, "metadata": True,
         "options": ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16", "COMPRESS=DEFLATE"]},
        {"name": "full_width_tile", "dtype": "Byte", "width": 16, "count": 3,
         "transform": [1, 2, 0, 20, 0, -3], "epsg": 32631,
         "options": ["TILED=YES", "BLOCKXSIZE=16", "BLOCKYSIZE=16",
                     "COMPRESS=LZW", "INTERLEAVE=BAND"]},
        {"name": "fractional_nodata", "dtype": "UInt16", "nodata": .5},
        {"name": "out_of_range_nodata", "dtype": "Byte", "nodata": -.5},
        {"name": "nan_nodata", "dtype": "Float32", "nodata": "nan"},
        {"name": "integer_nan_nodata", "dtype": "Byte", "nodata": "nan"},
        {"name": "infinite_nodata", "dtype": "Float32", "nodata": "inf"},
        {"name": "negative_infinite_nodata", "dtype": "Float32", "nodata": "-inf"},
        {"name": "float_out_of_range_nodata", "dtype": "Float32", "nodata": 1e40},
        {"name": "rgba", "dtype": "Byte", "count": 4},
        {"name": "jp2_gray_nodata", "driver": "JP2OpenJPEG", "dtype": "Byte",
         "width": 16, "height": 8, "count": 3, "embedded_nodata": 7,
         "transform": [100, 10, 0, 200, 0, -10], "epsg": 32631,
         "options": ["REVERSIBLE=YES", "QUALITY=100", "GeoJP2=NO", "GMLJP2=NO"]},
        {"name": "jp2_rgb_four", "driver": "JP2OpenJPEG", "dtype": "Byte",
         "width": 16, "height": 8, "count": 4,
         "colors": ["RedBand", "GreenBand", "BlueBand", "Undefined"],
         "options": ["REVERSIBLE=YES", "QUALITY=100", "ALPHA=NO",
                     "GeoJP2=NO", "GMLJP2=NO"]},
        *[
            {"name": "jp2_box_" + kind, "driver": "JP2OpenJPEG", "dtype": "Byte",
             "width": 16, "height": 8, "box": {"kind": kind, "payload": payload},
             "discovery_unavailable": kind in ("jp2i", "xxxx"),
             "options": ["REVERSIBLE=YES", "QUALITY=100", "GeoJP2=NO", "GMLJP2=NO"]}
            for kind, payload in (("rreq", "00000000000000"), ("uinf", ""),
                                  ("jp2i", "3c726f6f742f3e"), ("xxxx", ""))
        ],
        *[
            {"name": f"jp2_{name}", "driver": "JP2OpenJPEG", "dtype": "Byte",
             "width": width, "height": height,
             "options": ["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=1",
                         "GeoJP2=NO", "GMLJP2=NO", "BLOCKSIZE_STRICT=YES", f"BLOCKXSIZE={tile_width}",
                         f"BLOCKYSIZE={tile_height}"]}
            for name, width, height, tile_width, tile_height in (
                ("single_large", 2000, 1500, 2000, 1500),
                ("single_wide", 1100, 600, 1100, 600),
                ("single_tall", 1024, 1500, 1024, 1500),
                ("multiple_large", 3000, 2500, 2048, 2048),
                ("small_tiles", 80, 64, 16, 16),
                ("single_line", 1100, 1, 1100, 1),
                ("oversized", 2500, 2200, 4096, 4096),
                ("oversized_width", 500, 400, 1024, 400),
            )
        ],
        {"name": "safe_physical", "driver": "JP2OpenJPEG", "dtype": "UInt16",
         "source": "tests/data/sentinel2_safe/band_10m.jp2",
         "options": ["REVERSIBLE=YES", "QUALITY=100", "RESOLUTIONS=2",
                     "GeoJP2=YES", "GMLJP2=NO", "WRITE_METADATA=YES"],
         "dataset_tags": {"PRODUCT_LEVEL": "physical", "PHYSICAL_ONLY": "雪=a=b"},
         "named_tags": {"SCIENCE": {"text": "physical 雪=a=b"}}},
    ]


def encode(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (tuple, list)):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    return value


def observe(dataset, *, python_reference=False, metadata_domains=True):
    result = {name: encode(getattr(dataset, name)) for name in (
        "driver", "width", "height", "count", "shape", "indexes", "dtypes", "bounds", "res",
        "nodatavals", "nodata", "scales", "offsets", "descriptions", "units", "block_shapes",
    )}
    result["transform"] = list(dataset.transform)
    result["crs"] = dataset.crs.to_epsg() if dataset.crs is not None else None
    result["colorinterp"] = [value.name for value in dataset.colorinterp]
    for name in ("meta", "profile"):
        mapping = dict(getattr(dataset, name))
        mapping["crs"] = mapping["crs"].to_epsg() if mapping["crs"] is not None else None
        mapping["transform"] = list(mapping["transform"])
        result[name] = encode(mapping)
    result["namespaces"] = []
    result["tags"] = []
    for bidx in range(dataset.count + 1) if metadata_domains else ():
        names = dataset.tag_namespaces(bidx)
        if python_reference:
            names = [name for name in names if name != "DERIVED_SUBDATASETS"]
        result["namespaces"].append(names)
        result["tags"].append({
            name: dataset.tags(bidx, ns=name)
            for name in dict.fromkeys(["", *names, "example", "XML:example", "missing"])
        })
    return result


def produce(directory):
    from osgeo import gdal, osr

    if gdal.VersionInfo("RELEASE_NAME") != "3.8.4":
        raise RuntimeError("fixture production requires GDAL 3.8.4")
    gdal.UseExceptions()
    gdal.SetConfigOption("GDAL_PAM_ENABLED", "NO")
    embedded_nodata = {}
    for case in cases():
        path = directory / (case["name"] + (".jp2" if case.get("driver") == "JP2OpenJPEG" else ".tif"))
        if case.get("driver") == "JP2OpenJPEG":
            if "source" in case:
                source = gdal.Open(str(ROOT / case["source"]))
                dataset = gdal.GetDriverByName("VRT").CreateCopy("", source)
                dataset.SetMetadata(case["dataset_tags"])
                for name, items in case["named_tags"].items():
                    dataset.SetMetadata(items, name)
            else:
                source = None
                dataset = gdal.GetDriverByName("MEM").Create(
                    "", case["width"], case["height"], case.get("count", 1),
                    gdal.GetDataTypeByName(case["dtype"]))
                for index in range(1, dataset.RasterCount + 1):
                    band = dataset.GetRasterBand(index)
                    band.Fill(index)
                    if "nodata" in case:
                        band.SetNoDataValue(case["nodata"])
                    if "colors" in case:
                        band.SetColorInterpretation(getattr(gdal, "GCI_" + case["colors"][index - 1]))
                if "transform" in case:
                    dataset.SetGeoTransform(case["transform"])
                if "epsg" in case:
                    crs = osr.SpatialReference()
                    crs.ImportFromEPSG(case["epsg"])
                    dataset.SetProjection(crs.ExportToWkt())
            output = gdal.GetDriverByName("JP2OpenJPEG").CreateCopy(
                str(path), dataset, options=case["options"])
            output = dataset = source = None
            if "embedded_nodata" in case:
                tiff = directory / (case["name"] + "_embedded.tif")
                embedded = gdal.GetDriverByName("GTiff").Create(str(tiff), 1, 1, 1, gdal.GDT_Byte)
                embedded.SetGeoTransform(case["transform"])
                embedded.SetProjection(crs.ExportToWkt())
                embedded.GetRasterBand(1).SetNoDataValue(case["embedded_nodata"])
                embedded = None
                embedded = gdal.Open(str(tiff))
                embedded_nodata[path.name] = embedded.GetRasterBand(1).GetNoDataValue()
                embedded = None
                payload = bytes.fromhex("b14bf8bd083d4b43a5ae8cd7d5a6ce03") + tiff.read_bytes()
                with path.open("ab") as stream:
                    stream.write(struct.pack(">I4s", 8 + len(payload), b"uuid") + payload)
            if "box" in case:
                box = case["box"]
                payload = bytes.fromhex(box["payload"])
                with path.open("ab") as stream:
                    stream.write(struct.pack(">I4s", 8 + len(payload), box["kind"].encode()) + payload)
            continue
        dataset = gdal.GetDriverByName("GTiff").Create(
            str(path), case.get("width", 7), case.get("height", 5), case.get("count", 1),
            gdal.GetDataTypeByName(case["dtype"]), options=case.get("options", []),
        )
        if "transform" in case:
            dataset.SetGeoTransform(case["transform"])
        if "epsg" in case:
            crs = osr.SpatialReference()
            crs.ImportFromEPSG(case["epsg"])
            dataset.SetProjection(crs.ExportToWkt())
        for index in range(1, dataset.RasterCount + 1):
            band = dataset.GetRasterBand(index)
            band.Fill(index)
            if "nodata" in case:
                band.SetNoDataValue(float(case["nodata"]))
            if case.get("metadata"):
                band.SetDescription(["red雪", "", "blue"][index - 1])
                band.SetUnitType(["m", "", "reflectance"][index - 1])
                band.SetScale([.5, 1, 2][index - 1])
                band.SetOffset([1, -2, 0][index - 1])
                band.SetMetadataItem("bandkey", str(index))
        band = None
        if case.get("metadata"):
            dataset.SetMetadataItem("title", "雪=a=b")
            dataset.SetMetadataItem("empty", "")
            dataset.SetMetadataItem("λ", "雪 & text", "EXAMPLE")
            dataset.SetMetadata(["payload=<root>雪 &amp; λ</root>"], "xml:example")
            dataset.SetMetadata(["<root>雪 &amp; λ</root>"], "xml:document")
        dataset = None
    blocks = {}
    for path in [*directory.glob("*.jp2"), *(ROOT / "tests/data/jpeg2000" / name for name in JP2)]:
        dataset = gdal.Open(str(path))
        blocks[path.name] = [list(reversed(dataset.GetRasterBand(index).GetBlockSize()))
                             for index in range(1, dataset.RasterCount + 1)]
        dataset = None
    return {"gdal": gdal.VersionInfo("RELEASE_NAME"), "python": platform.python_version(),
            "jp2_blocks": blocks, "embedded_nodata": embedded_nodata}


def reference(paths):
    import rasterio

    if (rasterio.__version__, rasterio.__gdal_version__) != ("1.4.4", "3.10.3"):
        raise RuntimeError("presentation reference requires Rasterio 1.4.4 / GDAL 3.10.3")
    records = []
    for index, path in enumerate(paths):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", rasterio.errors.NotGeoreferencedWarning)
            with rasterio.open(path) as dataset:
                observed = observe(dataset, python_reference=True)
                if index < len(cases()) and "nodata" in cases()[index] and Path(path).suffix == ".tif":
                    value = float(cases()[index]["nodata"])
                    presented = value if rasterio.dtypes.in_dtype_range(value, dataset.dtypes[0]) else None
                    if encode(presented) != observed["nodata"]:
                        observed["_nodata_range_divergence"] = {
                            "stored": encode(value), "driver_observation": observed["nodata"],
                            "oracle": "rasterio.dtypes.in_dtype_range on the stored declaration",
                        }
                        observed["nodata"] = encode(presented)
                        observed["nodatavals"] = [encode(presented)] * dataset.count
                        for name in ("meta", "profile"):
                            observed[name]["nodata"] = encode(presented)
                records.append(observed)
    if not records:
        raise RuntimeError("empty dataset properties comparison")
    return {
        "rasterio": rasterio.__version__, "linked_gdal": rasterio.__gdal_version__,
        "python": platform.python_version(), "observations": records,
        "safe_numbers": [
            {"input": value, "expected": format(float(value), ".17g")}
            for value in ("10000.01", "12345.6789", "-1234.5678901234567",
                          "-0.0", "1e-5", "1e17", "1.2345678901234567e-100")
        ],
    }


def run(python, *args, data=None):
    completed = subprocess.run(
        [str(python.absolute()), "-I", "-B", "-X", "faulthandler",
         str(Path(__file__).resolve()), *args],
        input=data, capture_output=True, text=True,
    )
    if completed.returncode:
        print(f"reference subprocess {args[0]} failed: {completed.returncode}", file=sys.stderr)
        sys.stderr.write(completed.stderr)
        raise SystemExit(completed.returncode)
    return json.loads(completed.stdout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gdal-python", type=Path)
    parser.add_argument("--rasterio-python", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--produce", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--observe", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.produce:
        print(json.dumps(produce(args.produce)))
        return
    if args.observe:
        print(json.dumps(reference(json.load(sys.stdin)), ensure_ascii=False, allow_nan=False))
        return
    if args.gdal_python is None or args.rasterio_python is None:
        parser.error("--gdal-python and --rasterio-python are required")
    with tempfile.TemporaryDirectory(prefix="raster-properties-") as temporary:
        directory = Path(temporary)
        producer = run(args.gdal_python, "--produce", str(directory))
        native_blocks = producer.pop("jp2_blocks")
        if not native_blocks:
            raise RuntimeError("empty independent native JP2 block comparison")
        compared_blocks = set()
        paths = [directory / (case["name"] + (".jp2" if case.get("driver") == "JP2OpenJPEG" else ".tif"))
                 for case in cases()]
        paths += [ROOT / "tests/data/jpeg2000" / name for name in JP2]
        records = []
        observed = run(args.rasterio_python, "--observe", data=json.dumps(list(map(str, paths))))
        for path, expected in zip(paths, observed.pop("observations"), strict=True):
            if path.suffix in (".jp2", ".j2k"):
                if expected["block_shapes"] != native_blocks[path.name]:
                    raise RuntimeError(f"GDAL and Rasterio disagree on JP2 block geometry: {path.name}")
                compared_blocks.add(path.name)
            relative = ("tests/data/dataset_properties/" + path.name
                        if path.parent == directory else path.relative_to(ROOT).as_posix())
            record = {"path": relative, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "expected": expected}
            if "_nodata_range_divergence" in expected:
                record["nodata_range_divergence"] = expected.pop("_nodata_range_divergence")
            records.append(record)
        if compared_blocks != set(native_blocks):
            raise RuntimeError("incomplete independent native JP2 block comparison")
        manifest = {
            "schema": "cugeo.raster.dataset-properties/1", "producer": producer,
            "reference": observed,
            "reference_excluded_domains": ["DERIVED_SUBDATASETS"],
            "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "inputs": cases(), "cases": records,
        }
        rendered = json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.check:
            if PATH.read_text() != rendered:
                raise SystemExit("dataset property expectations differ from pinned reference")
            for path in paths:
                if path.parent == directory and (DATA / path.name).read_bytes() != path.read_bytes():
                    raise SystemExit(f"generated fixture differs: {path.name}")
        else:
            DATA.mkdir(parents=True, exist_ok=True)
            for path in paths:
                if path.parent == directory:
                    (DATA / path.name).write_bytes(path.read_bytes())
            PATH.write_text(rendered)
        print(f"dataset properties: {len(records)} files; {producer}; {observed}")


if __name__ == "__main__":
    main()
