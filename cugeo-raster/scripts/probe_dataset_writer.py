# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Probe writer references without importing cuGeo (on-demand, CPU only).

From the repository root, with libgdal/gdal-config 3.8.4 and Python build
headers installed for the GDAL bindings:

uv run --python 3.12 --project cugeo-raster --no-sync \
    --with GDAL==3.8.4 --with numpy==1.26.4 python \
    cugeo-raster/scripts/probe_dataset_writer.py --engine gdal
uv run --python 3.11 --project cugeo-raster --no-sync \
    --with rasterio==1.4.4 --with numpy==1.26.4 python \
    cugeo-raster/scripts/probe_dataset_writer.py --engine rasterio

An existing GDAL 3.8.4 environment can instead be selected using
UV_PROJECT_ENVIRONMENT=/path/to/reference-env with uv run --project
cugeo-raster --no-sync python and the same script/engine arguments.

GDAL must be 3.8.4; Rasterio must be 1.4.4 linked to GDAL 3.10.3.
JSON stdout records versions and checked results. --skip-write deliberately
omits a pixel mutation and must fail. Temporary files are removed on exit.
This probe establishes reference behavior, not cuGeo implementation support.
Dictionary profile copying runs only with Rasterio. GDAL checks encoding
facts directly. With declared nodata 7, the references leave zero in a
never-written band inside a pixel-interleaved block touched by another band;
untouched blocks and band-interleaved storage contain 7. These reference
results differ from the cuGeo writer contract's required uniform nodata-fill
initialization across layouts. Without declared nodata, cuGeo requires zero.
"""

import argparse
import json
import math
import platform
import tempfile
import warnings
from pathlib import Path

import numpy as np


def probe_nodata(root, engine):
    rows = []
    for dtype, nodata in (("uint8", 7), ("uint8", 7.5), ("uint8", 7.6),
                          ("int16", -7), ("int16", -7.5), ("int16", -7.6)):
        path = root / f"nodata-{dtype}-{nodata}.tif"
        fill = int(math.copysign(math.floor(abs(nodata) + 0.5), nodata))
        effective = math.trunc(nodata)
        patch = np.array([[42, effective]], dtype=dtype)
        expected = np.full((2, 3), fill, dtype=dtype)
        expected[0, :2] = patch[0]
        expected_mask = np.where(expected == effective, 0, 255).astype(np.uint8)
        if engine == "gdal":
            from osgeo import gdal

            sample_type = {"uint8": gdal.GDT_Byte, "int16": gdal.GDT_Int16}[dtype]
            ds = gdal.GetDriverByName("GTiff").Create(str(path), 3, 2, 1, sample_type)
            ds.GetRasterBand(1).SetNoDataValue(nodata)
            ds.GetRasterBand(1).WriteArray(patch)
            ds = None
            ds = gdal.Open(str(path))
            actual = ds.ReadAsArray()
            mask = ds.GetRasterBand(1).GetMaskBand().ReadAsArray()
            assert ds.GetRasterBand(1).GetNoDataValue() == nodata
            ds = None
        else:
            import rasterio

            with rasterio.open(path, "w", driver="GTiff", width=3, height=2,
                               count=1, dtype=dtype, nodata=nodata) as ds:
                ds.write(patch, indexes=1, window=((0, 1), (0, 2)))
            with rasterio.open(path) as ds:
                actual, mask = ds.read(1), ds.read_masks(1)
                assert ds.nodata == nodata
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(mask, expected_mask)
        rows.append(dict(case="nodata-fill-versus-mask", dtype=dtype,
                         declared_nodata=nodata, fill=fill, effective_comparison=effective,
                         pixels=actual.tolist(), mask=mask.tolist()))
    return rows


def probe_profile_blocks(root, engine):
    path = root / "short-full-width-tile.tif"
    copied_path = root / "short-full-width-copy.tif"
    expected = np.full((100, 256), 17, dtype=np.uint8)
    if engine == "gdal":
        from osgeo import gdal

        driver = gdal.GetDriverByName("GTiff")
        ds = driver.Create(str(path), 256, 100, 1, gdal.GDT_Byte,
                           options=["TILED=YES", "BLOCKXSIZE=256", "BLOCKYSIZE=256", "INTERLEAVE=PIXEL"])
        ds.GetRasterBand(1).WriteArray(expected)
        ds = None
        ds = gdal.Open(str(path))
        assert ds.GetMetadataItem("INTERLEAVE", "IMAGE_STRUCTURE") == "BAND"
        assert ds.GetRasterBand(1).GetBlockSize() == [256, 256]
        ds = None
        ds = driver.Create(str(copied_path), 256, 100, 1, gdal.GDT_Byte,
                           options=["TILED=NO", "BLOCKYSIZE=256", "INTERLEAVE=BAND"])
        ds.GetRasterBand(1).WriteArray(expected)
        ds = None
        ds = gdal.Open(str(copied_path))
        assert ds.GetRasterBand(1).GetBlockSize() == [256, 100]
        np.testing.assert_array_equal(ds.ReadAsArray(), expected)
        ds = None
    else:
        import rasterio

        with rasterio.open(path, "w", driver="GTiff", width=256, height=100, count=1,
                           dtype="uint8", tiled=True, blockxsize=256, blockysize=256,
                           interleave="pixel") as ds:
            ds.write(expected, indexes=1)
        with rasterio.open(path) as ds:
            copied = ds.profile.copy()
            assert copied["interleave"] == "band"
            assert copied["tiled"] is False
            assert (copied["blockxsize"], copied["blockysize"]) == (256, 256)
        with rasterio.open(copied_path, "w", **copied) as ds:
            ds.write(expected, indexes=1)
        with rasterio.open(copied_path) as ds:
            assert ds.block_shapes == [(100, 256)]
            np.testing.assert_array_equal(ds.read(1), expected)
    return dict(case="single-band-and-short-full-width-blocks",
                dictionary_profile_copy=engine == "rasterio",
                interleave="band", source_block=[256, 256], output_block=[100, 256])


def probe_unwritten_blocks(root, engine):
    rows = []
    for interleave in ("pixel", "band"):
        path = root / f"unwritten-{interleave}.tif"
        expected = np.full((2, 4, 4), 7, dtype=np.uint8)
        if interleave == "pixel":
            expected[1, :2] = 0
        expected[0, 0, 0] = 42
        if engine == "gdal":
            from osgeo import gdal

            ds = gdal.GetDriverByName("GTiff").Create(
                str(path), 4, 4, 2, gdal.GDT_Byte,
                options=[f"INTERLEAVE={interleave.upper()}", "BLOCKYSIZE=2"])
            for index in (1, 2):
                ds.GetRasterBand(index).SetNoDataValue(7)
            ds.GetRasterBand(1).WriteArray(np.array([[42]], dtype=np.uint8))
            ds = None
            ds = gdal.Open(str(path))
            actual = ds.ReadAsArray()
            ds = None
        else:
            import rasterio

            with rasterio.open(path, "w", driver="GTiff", width=4, height=4,
                               count=2, dtype="uint8", nodata=7, interleave=interleave,
                               blockysize=2) as ds:
                ds.write(np.array([[42]], dtype=np.uint8), indexes=1, window=((0, 1), (0, 1)))
            with rasterio.open(path) as ds:
                actual = ds.read()
        np.testing.assert_array_equal(actual, expected)
        rows.append(dict(case="reference-storage-dependent-unwritten-blocks",
                         interleave=interleave, pixels=actual.tolist()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", choices=("gdal", "rasterio"), required=True)
    parser.add_argument("--skip-write", action="store_true")
    args = parser.parse_args()
    versions = {"python": platform.python_version(), "numpy": np.__version__}
    if args.engine == "gdal":
        from osgeo import gdal

        gdal.UseExceptions()
        if gdal.VersionInfo() != "3080400":
            parser.error("GDAL 3.8.4 required")
        versions["gdal"] = gdal.VersionInfo("--version")
    else:
        import rasterio
        from rasterio.windows import Window

        if (rasterio.__version__, rasterio.__gdal_version__) != ("1.4.4", "3.10.3"):
            parser.error("Rasterio 1.4.4 with GDAL 3.10.3 required")
        versions.update(rasterio=rasterio.__version__, gdal=rasterio.__gdal_version__)
        warnings.filterwarnings("ignore", category=rasterio.errors.NotGeoreferencedWarning)

    rows = []
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for nodata in (None, 7):
            path = Path(directory) / f"pixels-{nodata}.tif"
            expected = np.full((3, 4, 5), 0 if nodata is None else nodata, dtype=np.uint8)
            expected[1] = 0
            expected[2, 1:3, 1:4] = 21
            expected[0, 1:3, 1:4] = 31
            expected[2, 1:3, 1:4] = 41
            expected[2, 2:3, 2:4] = 99
            patch = np.stack([np.full((2, 3), v, dtype=np.uint8) for v in (21, 31, 41)])
            if args.engine == "gdal":
                ds = gdal.GetDriverByName("GTiff").Create(str(path), 5, 4, 3, gdal.GDT_Byte)
                for index in (1, 2, 3):
                    if nodata is not None:
                        ds.GetRasterBand(index).SetNoDataValue(nodata)
                for band, data in zip((3, 1, 3), patch):
                    ds.GetRasterBand(band).WriteArray(data, xoff=1, yoff=1)
                if not args.skip_write:
                    ds.GetRasterBand(3).WriteArray(np.full((1, 2), 99, dtype=np.uint8), xoff=2, yoff=2)
                ds.SetMetadataItem("purpose", "writer-probe")
                ds = None
                ds = gdal.Open(str(path))
                actual = ds.ReadAsArray()
                assert ds.GetMetadataItem("purpose") == "writer-probe"
                assert ds.GetGeoTransform(can_return_null=True) is None
                assert not ds.GetProjection()
                ds = None
            else:
                profile = dict(driver="GTiff", width=5, height=4, count=3, dtype="uint8", nodata=nodata)
                with rasterio.open(path, "w", **profile) as ds:
                    ds.write(patch, indexes=[3, 1, 3], window=Window(1, 1, 3, 2))
                    if not args.skip_write:
                        ds.write(np.full((1, 2), 99, dtype=np.uint8), indexes=3, window=Window(2, 2, 2, 1))
                    ds.update_tags(purpose="writer-probe")
                with rasterio.open(path) as ds:
                    actual = ds.read()
                    assert ds.tags()["purpose"] == "writer-probe"
                    assert ds.crs is None and ds.transform.is_identity
                    copied = ds.profile.copy()
                copied.update(compress="lzw")
                clone = Path(directory) / f"copy-{nodata}.tif"
                with rasterio.open(clone, "w", **copied) as ds:
                    ds.write(actual)
                with rasterio.open(clone) as ds:
                    np.testing.assert_array_equal(ds.read(), expected)
                    assert ds.crs is None and ds.transform.is_identity
                    assert ds.tags() == {}
            np.testing.assert_array_equal(actual, expected)
            rows.append(dict(case="reference-selected-overlap-unwritten", nodata=nodata,
                             dictionary_profile_copy=args.engine == "rasterio", pixels=actual.tolist()))

        path = Path(directory) / "mask.tif"
        expected_mask = np.zeros((3, 4), dtype=np.uint8)
        expected_mask[1, 1:3] = 255
        if args.engine == "gdal":
            with gdal.config_option("GDAL_TIFF_INTERNAL_MASK", "YES"):
                ds = gdal.GetDriverByName("GTiff").Create(str(path), 4, 3, 1, gdal.GDT_Byte)
                ds.CreateMaskBand(gdal.GMF_PER_DATASET)
                ds.GetRasterBand(1).GetMaskBand().WriteArray(np.array([[1, 128]], dtype=np.uint8), xoff=1, yoff=1)
                ds.GetRasterBand(1).WriteArray(np.full((3, 4), 9, dtype=np.uint8))
                ds = None
            ds = gdal.Open(str(path))
            mask = ds.GetRasterBand(1).GetMaskBand().ReadAsArray()
            np.testing.assert_array_equal(ds.ReadAsArray(), np.full((3, 4), 9, dtype=np.uint8))
            assert ds.GetRasterBand(1).GetMaskFlags() == gdal.GMF_PER_DATASET
            ds = None
        else:
            from rasterio.enums import MaskFlags

            with rasterio.Env(GDAL_TIFF_INTERNAL_MASK=True):
                with rasterio.open(path, "w", driver="GTiff", width=4, height=3, count=1, dtype="uint8") as ds:
                    ds.write_mask(np.array([[1, 128]], dtype=np.uint8), window=Window(1, 1, 2, 1))
                    ds.write(np.full((3, 4), 9, dtype=np.uint8), indexes=1)
            with rasterio.open(path) as ds:
                mask = ds.read_masks(1)
                np.testing.assert_array_equal(ds.read(1), np.full((3, 4), 9, dtype=np.uint8))
                assert ds.mask_flag_enums == ([MaskFlags.per_dataset],)
        np.testing.assert_array_equal(mask, expected_mask)
        rows.append(dict(case="partial-internal-mask-then-pixels", mask=mask.tolist()))
        rows.extend(probe_nodata(root, args.engine))
        rows.append(probe_profile_blocks(root, args.engine))
        rows.extend(probe_unwritten_blocks(root, args.engine))

    if not rows:
        raise AssertionError("no reference cases checked")
    print(json.dumps(dict(reference=versions, cases=rows), indent=2))


if __name__ == "__main__":
    main()
