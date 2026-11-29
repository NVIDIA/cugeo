# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Per-image overview association checked against GDAL 3.8.4's GTiff driver.

Every image's overview list from the C query, its ``overview_count`` and the
dataset-level list must name the IFDs GDAL reports as that image's overviews:
the plain open for image 0 and ``GTIFF_DIR:off:<offset>`` for any other image.
``tools/test-native.sh`` sets ``CUGEO_RASTER_REQUIRE_GDAL_ORACLE=1``, which turns
a missing or different GDAL into a failure instead of a skip.
"""

import ctypes as ct
import os
import pathlib
import struct
import sys
import tempfile
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster._ffi.library import _library_path
from cugeo.raster._ffi.structures import _Error

GDAL_REFERENCE = "3.8.4"
REQUIRE_ORACLE = "CUGEO_RASTER_REQUIRE_GDAL_ORACLE"
SUCCESS = 0
NEW_SUBFILE_REDUCED = 1
NEW_SUBFILE_MASK = 4


def _gdal():
    """The pinned GDAL, or a failure when ``REQUIRE_ORACLE`` is set, or a skip
    that prints ``UNTESTED: <reason>``."""
    try:
        from osgeo import gdal
    except ImportError as error:
        reason = f"GDAL {GDAL_REFERENCE} Python bindings are unavailable ({error})"
    else:
        release = gdal.VersionInfo("RELEASE_NAME")
        if release == GDAL_REFERENCE:
            gdal.UseExceptions()
            return gdal
        reason = f"the overview oracle is GDAL {GDAL_REFERENCE}, found {release}"
    if os.environ.get(REQUIRE_ORACLE) == "1":
        raise RuntimeError(f"{REQUIRE_ORACLE}=1 requires GDAL {GDAL_REFERENCE}: {reason}")
    print(f"UNTESTED: {reason}", file=sys.stderr)
    raise unittest.SkipTest(f"UNTESTED: {reason}")


def _native():
    library = ct.CDLL(str(_library_path()))
    library.cugeo_raster_dataset_open_v1.argtypes = [
        ct.c_char_p,
        ct.POINTER(ct.c_void_p),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_open_v1.restype = ct.c_uint32
    library.cugeo_raster_dataset_release_v1.argtypes = [ct.c_void_p]
    library.cugeo_raster_dataset_release_v1.restype = None
    library.cugeo_raster_dataset_get_overview_indices_v1.argtypes = [
        ct.c_void_p,
        ct.c_uint64,
        ct.POINTER(ct.c_uint64),
        ct.c_size_t,
        ct.POINTER(ct.c_size_t),
        ct.POINTER(_Error),
    ]
    library.cugeo_raster_dataset_get_overview_indices_v1.restype = ct.c_uint32
    return library


def _error():
    error = _Error()
    error.abi_size = ct.sizeof(_Error)
    return error


def _classic_tiff(images):
    """Little-endian classic TIFF with one uint8 strip per image.

    Each image is a dict with ``w`` and ``h`` and optionally ``nst``
    (NewSubfileType), ``bands``, ``next`` (index of the next IFD) and ``subs``
    (indices listed in its SubIFDs tag).
    """

    def entries(image):
        tags = []
        if image.get("nst", 0):
            tags.append((254, 4, 1, image["nst"]))
        bands = image.get("bands", 1)
        tags += [
            (256, 4, 1, image["w"]),
            (257, 4, 1, image["h"]),
            (258, 3, 1, 8),
            (259, 3, 1, 1),
            (262, 3, 1, 1),
            (273, 4, 1, None),
            (277, 3, 1, bands),
            (278, 4, 1, image["h"]),
            (279, 4, 1, image["w"] * image["h"] * bands),
            (284, 3, 1, 1),
        ]
        if image.get("subs"):
            tags.append((330, 4, len(image["subs"]), None))
        return tags

    cursor = 8
    ifd_offsets = []
    for image in images:
        ifd_offsets.append(cursor)
        cursor += 2 + 12 * len(entries(image)) + 4
    sub_arrays = {}
    for index, image in enumerate(images):
        if len(image.get("subs", ())) > 1:
            sub_arrays[index] = cursor
            cursor += 4 * len(image["subs"])
    pixels = []
    for image in images:
        pixels.append(cursor)
        cursor += image["w"] * image["h"] * image.get("bands", 1)

    data = bytearray(b"II" + struct.pack("<HI", 42, ifd_offsets[0]))
    for index, image in enumerate(images):
        tags = entries(image)
        data += struct.pack("<H", len(tags))
        for tag, field_type, count, value in tags:
            if tag == 273:
                value = pixels[index]
            elif tag == 330:
                value = sub_arrays.get(index, ifd_offsets[image["subs"][0]])
            if field_type == 3:
                data += struct.pack("<HHIHH", tag, field_type, count, value, 0)
            else:
                data += struct.pack("<HHII", tag, field_type, count, value)
        following = image.get("next")
        data += struct.pack("<I", 0 if following is None else ifd_offsets[following])
    for index in sorted(sub_arrays):
        for child in images[index]["subs"]:
            data += struct.pack("<I", ifd_offsets[child])
    for index, image in enumerate(images):
        size = image["w"] * image["h"] * image.get("bands", 1)
        data += bytes((index * 16 + value) % 256 for value in range(size))
    return bytes(data)


R = NEW_SUBFILE_REDUCED
M = NEW_SUBFILE_MASK

# Directory graphs that separate the association rules: SubIFD children,
# next-IFD chains, both together, later full-resolution pages, masks, band
# count mismatches, and SubIFDs hung off pages or overviews.
GRAPHS = {
    "sub_ifd_pyramid_with_mask": [
        {"w": 4, "h": 4, "subs": [1, 2]},
        {"w": 2, "h": 2, "nst": R},
        {"w": 4, "h": 4, "nst": M},
    ],
    "next_ifd_pyramid": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 2, "h": 2, "nst": R, "next": 2},
        {"w": 1, "h": 1, "nst": R},
    ],
    "sub_ifd_and_next_ifd": [
        {"w": 4, "h": 4, "next": 1, "subs": [2]},
        {"w": 2, "h": 2, "nst": R},
        {"w": 3, "h": 3, "nst": R},
    ],
    "pages_with_next_ifd_overviews": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 2, "h": 2, "nst": R, "next": 2},
        {"w": 8, "h": 8, "next": 3},
        {"w": 4, "h": 4, "nst": R, "next": 4},
        {"w": 3, "h": 3, "nst": R},
    ],
    "page_with_sub_ifd_overview": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 8, "h": 8, "subs": [2]},
        {"w": 2, "h": 2, "nst": R},
    ],
    "band_count_mismatch": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 2, "h": 2, "nst": R, "bands": 3, "next": 2},
        {"w": 1, "h": 1, "nst": R},
    ],
    "chain_overview_with_sub_ifds": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 2, "h": 2, "nst": R, "subs": [2]},
        {"w": 1, "h": 1, "nst": R},
    ],
    "nested_sub_ifds": [
        {"w": 4, "h": 4, "subs": [1]},
        {"w": 2, "h": 2, "nst": R, "subs": [2]},
        {"w": 1, "h": 1, "nst": R},
    ],
    "masks_in_chain": [
        {"w": 4, "h": 4, "next": 1},
        {"w": 4, "h": 4, "nst": M, "next": 2},
        {"w": 2, "h": 2, "nst": R, "next": 3},
        {"w": 2, "h": 2, "nst": R | M},
    ],
    "reduced_first_ifd": [
        {"w": 2, "h": 2, "nst": R, "next": 1},
        {"w": 4, "h": 4, "next": 2},
        {"w": 1, "h": 1, "nst": R},
    ],
}


class TestOverviewAssociation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gdal = _gdal()
        cls.native = _native()

    def gdal_overview_offsets(self, path, image):
        """IFD offsets GDAL reports as overviews of ``image``, in its order."""
        name = (
            str(path)
            if image.index == 0
            else f"GTIFF_DIR:off:{image.ifd_offset}:{path}"
        )
        dataset = self.gdal.Open(name)
        band = dataset.GetRasterBand(1)
        return [
            int(band.GetOverview(level).GetMetadataItem("IFD_OFFSET", "TIFF"))
            for level in range(band.GetOverviewCount())
        ]

    def native_overview_indices(self, handle, image_index):
        required = ct.c_size_t()
        error = _error()
        code = self.native.cugeo_raster_dataset_get_overview_indices_v1(
            handle, image_index, None, 0, ct.byref(required), ct.byref(error)
        )
        self.assertEqual(code, SUCCESS, error.message)
        buffer = (ct.c_uint64 * max(required.value, 1))()
        code = self.native.cugeo_raster_dataset_get_overview_indices_v1(
            handle,
            image_index,
            buffer,
            required.value,
            ct.byref(required),
            ct.byref(error),
        )
        self.assertEqual(code, SUCCESS, error.message)
        return [int(value) for value in buffer[: required.value]]

    def assert_matches_gdal(self, path):
        with cugeo.raster.open(path) as dataset:
            images = dataset.metadata.images
        handle = ct.c_void_p()
        error = _error()
        code = self.native.cugeo_raster_dataset_open_v1(
            str(path).encode(), ct.byref(handle), ct.byref(error)
        )
        self.assertEqual(code, SUCCESS, error.message)
        try:
            associated = 0
            for image in images:
                with self.subTest(image=image.index):
                    indices = self.native_overview_indices(handle, image.index)
                    expected = self.gdal_overview_offsets(path, image)
                    self.assertEqual(
                        [images[index].ifd_offset for index in indices], expected
                    )
                    self.assertEqual(image.overview_count, len(expected))
                    associated += len(indices)
            return associated, self.native_overview_indices(handle, 0)
        finally:
            self.native.cugeo_raster_dataset_release_v1(handle)

    def test_cugeo_raster_cog_pyramid_matches_gdal(self):
        height, width = 129, 257
        source = np.arange(height * width, dtype=np.uint16).reshape(1, height, width)
        profile = cugeo.raster.RasterWriteProfile(
            driver="COG",
            width=width,
            height=height,
            count=1,
            dtype="uint16",
            transform=cugeo.raster.Affine(2.0, 0.0, 400_000.0, 0.0, -2.0, 4_900_000.0),
            crs=cugeo.raster.CRS.from_epsg(32618),
            pixel_interpretation="area",
            nodata=0,
            colorinterp=("gray",),
            compression="lzw",
            block_shape=(64, 64),
            overview_factors=(2, 4, 8),
            overview_resampling=cugeo.raster.enums.Resampling.nearest,
        )
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "pyramid.tif"
            with cugeo.raster.open(path, "w", profile=profile) as writer:
                writer.write(source)
            associated, base_overviews = self.assert_matches_gdal(path)
            self.assertEqual(len(base_overviews), len(profile.overview_factors))
            self.assertEqual(associated, len(profile.overview_factors))

    def test_directory_graphs_match_gdal(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, graph in GRAPHS.items():
                with self.subTest(graph=name):
                    path = pathlib.Path(directory) / f"{name}.tif"
                    path.write_bytes(_classic_tiff(graph))
                    self.assert_matches_gdal(path)


if __name__ == "__main__":
    unittest.main()
