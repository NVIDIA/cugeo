# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand metadata through retained CUDA routes; run under gpu_run admission."""

import os
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import cugeo.raster as raster
from python_tests.test_writer_metadata import observe
from python_tests.test_raster_write_gpu import _rpc


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_WRITER_METADATA_GPU") == "1", "on-demand real CUDA writer metadata")
class TestWriterMetadataGpu(unittest.TestCase):
    def test_tiled_geotiff_metadata_and_cog_layout(self):
        import cupy as cp
        reference = os.environ.get("CUGEO_GDAL_REFERENCE_PYTHON")
        self.assertTrue(reference, "CUGEO_GDAL_REFERENCE_PYTHON must name GDAL 3.8.4")
        validate = """
import json, sys
from osgeo import gdal
from osgeo_utils.samples.validate_cloud_optimized_geotiff import validate
gdal.UseExceptions()
dataset = gdal.Open(sys.argv[1])
warnings, errors, details = validate(dataset, check_tiled=True, full_check=True)
print(json.dumps(dict(errors=errors, details=details)))
"""
        cases = (
            ("uint8", ["gray"], "area", raster.Affine(10, 0, 500000, 0, -10, 4200000), (35, 47), "deflate", 0),
            ("uint16", ["red", "green", "blue"], "point", raster.Affine(10, 2, 500000, 1, -10, 4200000), (35, 47), "deflate", 0),
            ("float32", ["red", "green", "blue", "alpha"], "area", raster.Affine(10, 0, 500000, 0, -10, 4200000), (35, 47), "deflate", 0),
            ("uint16", ["gray", "alpha", "undefined"], "point", raster.Affine(10, 2, 500000, 1, -10, 4200000), (193, 257), "none", 70000),
            ("float32", ["gray", "undefined", "undefined", "undefined", "undefined"], "area", raster.Affine(10, 0, 500000, 0, -10, 4200000), (35, 47), "deflate", 200000),
        )
        for bigtiff in ("no", "yes"):
            for dtype, colors, interpretation, transform, (height, width), compression, metadata_size in cases:
                with self.subTest(bigtiff=bigtiff, dtype=dtype, colors=colors), tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "output.tif"
                    label = "雪 & grid" + "x" * metadata_size
                    expected = (np.arange(len(colors) * height * width) % 127).astype(dtype).reshape(len(colors), height, width)
                    with cp.cuda.Stream(non_blocking=True) as stream:
                        source = cp.asarray(expected)
                        with raster.open(path, "w", driver="GTiff", width=width, height=height,
                                         count=len(colors), dtype=dtype, colorinterp=colors,
                                         transform=transform, crs=raster.CRS.from_epsg(32631),
                                         pixel_interpretation=interpretation, nodata=126,
                                         descriptions=[f"band {i}" for i in range(len(colors))],
                                         metadata={0: {"custom": {"label": label}}},
                                         tiled=True, blockxsize=16, blockysize=16,
                                         compress=compression, bigtiff=bigtiff) as writer:
                            writer.write(source, stream=stream)
                    observed = observe(path, {0: ["custom"]})
                    np.testing.assert_array_equal(observed["pixels"], expected[0] if len(colors) == 1 else expected)
                    self.assertEqual(observed["transform"], list(transform.to_gdal()))
                    self.assertEqual(observed["crs"], "32631")
                    self.assertEqual(observed["colors"], [{"undefined": 0, "gray": 1, "red": 3, "green": 4, "blue": 5, "alpha": 6}[color] for color in colors])
                    self.assertEqual(observed["descriptions"], [f"band {i}" for i in range(len(colors))])
                    self.assertEqual(observed["domains"]["0"]["custom"], {"label": label})
                    result = subprocess.run(["uv", "run", "--offline", "--no-project", "--python", reference,
                                             "python", "-c", validate, str(path)],
                                            text=True, capture_output=True, check=True)
                    self.assertEqual(json.loads(result.stdout)["errors"], [])

    def test_jp2_band_metadata_refuses_before_acceptance(self):
        for metadata in ({"descriptions":["band"]}, {"units":["m"]},
                         {"metadata":{1:{"custom":{"key":"value"}}}}):
            with self.subTest(metadata=metadata), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "output.jp2"
                path.write_bytes(b"old destination")
                with self.assertRaises(raster.UnsupportedError) as caught:
                    raster.open(path, "w", driver="nvJPEG2000", width=32, height=24, count=1, dtype="uint16", **metadata)
                self.assertEqual(caught.exception.code, 2)
                self.assertEqual(path.read_bytes(), b"old destination")
                self.assertEqual(list(Path(directory).iterdir()), [path])

    def test_actual_retained_device_and_jp2_host_routes(self):
        import cupy as cp
        for driver, device in (("GTiff", True), ("nvJPEG2000", True), ("nvJPEG2000", False), ("nvJPEG2000", None)):
            with self.subTest(driver=driver, device=device), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / "output"
                metadata = {0: {"": {"TITLE": "雪 & a=b", "AREA_OR_POINT": "Point"}, "custom": {"key": "μ & <a=b>\r\nmetadata-owner-marker"},
                                "xml:doc": '<?xml version="1.0"?><root note="a&#9; b&#13;&#10;c">μ=a=b\r\nnext</root>'}}
                creation = dict(driver=driver, width=32, height=24, count=1, dtype="uint16", metadata=metadata,
                                transform=raster.Affine(10,0,500000,0,-10,4200000), crs=raster.CRS.from_epsg(32631),
                                pixel_interpretation="point", scales=[0.5], offsets=[1.25], rpcs=raster.rpc.RPC._from_native(_rpc()))
                if driver == "GTiff": creation.update(descriptions=["μ & a=b\r\nnext"], units=["m/s\r\nunit"])
                expected = (np.arange(32 * 24, dtype=np.uint16) * 3 + 7).reshape(1, 24, 32)
                with cp.cuda.Stream(non_blocking=True) as producer:
                    source = cp.asarray(expected)
                    source += cp.uint16(1)
                producer.synchronize()
                writer = raster.open(path, "w", **creation)
                metadata[0]["custom"]["key"] = "mutated"
                if device is None:
                    expected.fill(0)
                elif device:
                    with producer:
                        source -= cp.uint16(1)
                        writer.write(source, stream=producer.ptr)
                        source.fill(99)
                else:
                    writer.write(expected)
                    expected_copy = expected.copy()
                    expected.fill(99)
                    expected = expected_copy
                del source
                writer.close()
                self.assertEqual(writer.receipt.backend, "nvtiff" if driver == "GTiff" else "nvjpeg2000")
                reference = observe(path, {0: ["", "custom", "xml:doc"]})
                self.assertEqual(reference["pixels"], expected[0].tolist())
                self.assertEqual(reference["domains"]["0"]["custom"], {"key": "μ & <a=b>\r\nmetadata-owner-marker"})
                self.assertEqual(reference["domains"]["0"][""], {"TITLE": "雪 & a=b", "AREA_OR_POINT": "Point"})
                with raster.open(path) as reader:
                    self.assertEqual(reader.tags(ns="custom"), reference["domains"]["0"]["custom"])
                    self.assertEqual(reader.tags(ns="xml:doc"), {"xml:doc": reference["domains"]["0"]["xml:doc"][0]})
                    self.assertEqual(list(reader.descriptions), reference["descriptions"])
                    self.assertEqual(list(reader.units), reference["units"])
                    self.assertEqual(reader.scales, (0.5,))
                    self.assertEqual(reader.offsets, (1.25,))
                    self.assertEqual(reader.metadata.georeference.rpcs._native_values(), _rpc())
                if driver == "nvJPEG2000":
                    self.assertEqual(path.read_bytes().count(b"metadata-owner-marker"), 1)
                self.assertEqual(reference["transform"], [500000,10,0,4200000,0,-10])
                self.assertEqual(reference["crs"], "32631")
                self.assertEqual(reference["colors"], [1])
                self.assertEqual(len(list(Path(directory).iterdir())), 1)


if __name__ == "__main__": unittest.main()
