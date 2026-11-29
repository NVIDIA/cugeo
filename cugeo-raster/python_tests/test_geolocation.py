# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier public registration/admission; expected metadata is input-derived."""

import ctypes as ct
import gc
import struct
import threading
import unittest
import weakref

import numpy as np
from affine import Affine

from cugeo.raster.geolocation import GeolocationGrid, _source_grid
from cugeo.raster._ffi.errors import CugeoRasterError, UnsupportedError, ResourceLimitError, error_record
from cugeo.raster._ffi.facade import library
from cugeo.raster._ffi.structures import _GeolocationOptions
from cugeo.raster.warp import reproject


class GeolocationAdmission(unittest.TestCase):
    def test_device_coordinate_masks_are_capability_refusals(self):
        class Field:
            def __init__(self, **metadata):
                self.__cuda_array_interface__ = dict(
                    shape=(2, 2), typestr="<f8", data=(4096, True),
                    strides=(24, 8), version=3, stream=None, **metadata)

        boolean_mask = Field()
        boolean_mask.__cuda_array_interface__.update(typestr="|b1", data=(8192, True))
        for axis in (0, 1):
            for mask in (False, {}, boolean_mask):
                fields = [Field(), Field()]
                fields[axis] = Field(mask=mask)
                with self.subTest(axis=axis, mask=type(mask).__name__):
                    with self.assertRaises(UnsupportedError) as caught:
                        with GeolocationGrid(*fields, source_shape=(4, 4), crs=4326):
                            pass
                    self.assertIs(type(caught.exception), UnsupportedError)
            for metadata in ({}, {"mask": None}):
                with GeolocationGrid(Field(**metadata), Field(**metadata),
                                     source_shape=(4, 4), crs=4326) as grid:
                    for coordinate in ("x", "y"):
                        self.assertEqual(grid.metadata[coordinate]["residency"], "cuda")
                        self.assertEqual(grid.metadata[coordinate]["dtype"], "float64")

    def test_independent_storage_and_explicit_registration_are_preserved(self):
        x = np.arange(30, dtype=np.float32).reshape(5, 6)[::2, 1::2]
        y = np.arange(63, dtype=np.float64).reshape(7, 9)[1:7:2, 2:8:2]
        before = x.copy(), y.copy()
        with GeolocationGrid(x, y, source_shape=(23, 31), crs="EPSG:32631",
                             offsets=(7., -3.), steps=(-2., 5.), convention="center", x_nodata=float("nan")) as grid:
            info = grid.metadata
            self.assertEqual(info["source_shape"], [23, 31])
            self.assertEqual(info["node_shape"], [3, 3])
            self.assertEqual(info["offsets"], [7., -3.])
            self.assertEqual(info["steps"], [-2., 5.])
            self.assertEqual(info["convention"], "center")
            self.assertEqual(info["x"]["dtype"], "float32")
            self.assertEqual(info["y"]["dtype"], "float64")
            self.assertEqual(info["x"]["strides"], list(x.strides))
            self.assertEqual(info["y"]["strides"], list(y.strides))
            self.assertEqual(info["x_nodata_bits"], struct.unpack("Q", struct.pack("d", float("nan")))[0])
            self.assertTrue(grid.crs.equals("EPSG:32631"))
        np.testing.assert_array_equal(x, before[0])
        np.testing.assert_array_equal(y, before[1])

    def test_raw_pair_defaults_and_separable_axes_use_native_geometry(self):
        x = np.array([[2., 5., 9.]], dtype=np.float32)
        y = np.array([[11., 7., 3.]], dtype=np.float64)
        with GeolocationGrid.from_pair(x, y, source_shape=(7, 13), crs=4326) as pair:
            info = pair.metadata
            self.assertEqual(info["form"], "separable")
            self.assertEqual(info["node_shape"], [3, 3])
            self.assertEqual(info["steps"], [13 / 3, 7.])
            self.assertEqual(info["offsets"], [0., 0.])
            self.assertEqual(info["convention"], "corner")
        with GeolocationGrid(x, y, source_shape=(7, 13), crs=4326) as dense:
            self.assertEqual(dense.metadata["node_shape"], [1, 3])
            self.assertEqual(dense.metadata["form"], "dense")
        with GeolocationGrid(x[0], y[0, :2], source_shape=(7, 13), crs=4326,
                             separable=True, steps=(-3., 2.)) as axes:
            self.assertEqual(axes.metadata["node_shape"], [2, 3])
        xx, yy = np.indices((2, 4), dtype=np.float64)
        with GeolocationGrid.from_pair(xx, yy, source_shape=(7, 13), crs=4326) as pair:
            self.assertEqual(pair.metadata["form"], "dense")
            self.assertEqual(pair.metadata["steps"], [13 / 4, 7 / 2])

    def test_owned_pair_metadata_is_admitted_before_execution(self):
        x = np.array([[2., 5., 9.]], dtype=np.float32)
        y = np.array([[11., 7., 3.]], dtype=np.float64)
        before = x.copy(), y.copy()
        retained = 8192
        with self.assertRaises(ResourceLimitError) as failure:
            _source_grid((x, y), (7, 13), 4326,
                host_memory_budget_bytes=retained+1, retained_input_bytes=retained)
        self.assertEqual(failure.exception.code, 8)
        grid, owned = _source_grid((x, y), (7, 13), 4326,
            host_memory_budget_bytes=1 << 20, retained_input_bytes=retained)
        try:
            self.assertTrue(owned)
            self.assertGreater(grid._file_retained_bytes, 0)
            self.assertLess(grid._file_retained_bytes+retained, 1 << 20)
            info = grid.metadata
            self.assertEqual(info['steps'], [13/3, 7.])
            self.assertEqual(info['offsets'], [0., 0.])
            self.assertEqual(info['source_shape'], [7, 13])
            self.assertEqual(info['node_shape'], [3, 3])
            self.assertEqual(info['form'], 'separable')
        finally:
            grid.close()
        from cugeo.raster._ffi import arrays
        options = _GeolocationOptions()
        options.abi_size = ct.sizeof(options)
        options.form, options.source_width, options.source_height = 2, 13, 7
        options.x, _ = arrays._geolocation_field(x)
        options.y, _ = arrays._geolocation_field(y)
        options.crs = b"EPSG:4326"
        options.host_memory_budget_bytes = options.retained_input_bytes = retained
        handle, admitted = ct.c_void_p(123), ct.c_size_t(333)
        error = error_record()
        code = library().cugeo_raster_geolocation_grid_create(ct.byref(options),
            ct.byref(handle), ct.byref(admitted), ct.byref(error))
        self.assertEqual(code, 8)
        self.assertFalse(handle.value)
        self.assertEqual(admitted.value, 0)
        np.testing.assert_array_equal(x, before[0])
        np.testing.assert_array_equal(y, before[1])

    def test_source_crs_conflicts_and_forms_fail_before_execution(self):
        x = np.zeros((2, 2), dtype=np.float64)
        with GeolocationGrid(x, x, source_shape=(2, 2), crs=4326) as grid:
            self.assertEqual(_source_grid(grid, (3, 2, 2), "EPSG:4326"), (grid, False))
            for shape, crs in (((2, 3), None), ((2, 2), 3857)):
                with self.assertRaises(ValueError):
                    _source_grid(grid, shape, crs)
            with self.assertRaises(ValueError):
                _source_grid((x, x), (2, 2), None)
            for value in ((), (x,), [], object()):
                with self.assertRaises(TypeError):
                    _source_grid(value, (2, 2), 4326)

    def test_invalid_metadata_and_unsupported_dtype_are_distinct(self):
        x = np.zeros((2, 2), dtype=np.float64)
        for kwargs in (dict(source_shape=(0, 2)), dict(steps=(0, 1)), dict(steps=(1, float("inf"))),
                       dict(offsets=(float("nan"), 0)), dict(convention="node")):
            with self.subTest(kwargs=kwargs), self.assertRaises((ValueError, CugeoRasterError)):
                GeolocationGrid(x, x, **(dict(source_shape=(2, 2), crs=4326) | kwargs))
        for field in (x.astype(np.int32), x.astype(">f8")):
            with self.assertRaises(UnsupportedError):
                GeolocationGrid(field, x, source_shape=(2, 2), crs=4326)
        for field in (x[:0], x[:, ::-1]):
            with self.assertRaises(ValueError):
                GeolocationGrid(field, x, source_shape=(2, 2), crs=4326)
        with self.assertRaises(CugeoRasterError) as failure:
            GeolocationGrid(x, x[:1], source_shape=(2, 2), crs=4326)
        self.assertEqual(failure.exception.code, 1)

    def test_invalid_registered_crs_precedes_host_execution_capability(self):
        image=np.zeros((2,2),dtype=np.float32)
        output=np.full_like(image,197)
        x=np.array([[0.,1.],[0.,1.]])
        y=np.array([[0.,0.],[1.,1.]])
        with GeolocationGrid(x,y,source_shape=image.shape,crs=4326) as grid:
            options=dict(src_geoloc_array=grid,dst_transform=Affine.identity(),dst_crs=4326)
            with self.assertRaises(ValueError):
                reproject(image,output,**options,src_crs=3857)
            with self.assertRaises(UnsupportedError):
                reproject(image,output,**options)
        np.testing.assert_array_equal(output,197)

    def test_device_metadata_is_not_dereferenced_or_probed(self):
        class Field:
            __cuda_array_interface__ = dict(shape=(2, 2), typestr="<f8", data=(4096, True), strides=(24, 8), version=3, stream=None)
        with GeolocationGrid(Field(), np.zeros((2, 2), dtype=np.float32), source_shape=(4, 4), crs=4326) as grid:
            self.assertEqual(grid.metadata["x"]["residency"], "cuda")
            self.assertEqual(grid.metadata["y"]["residency"], "host")
        Field.__cuda_array_interface__ = Field.__cuda_array_interface__ | {"stream": 0}
        with self.assertRaises(ValueError):
            GeolocationGrid(Field(), Field(), source_shape=(4, 4), crs=4326)

    def test_native_and_python_affinity_close_and_borrowed_owners(self):
        x = np.zeros((2, 2), dtype=np.float64)
        reference = weakref.ref(x)
        grid = GeolocationGrid(x, x, source_shape=(2, 2), crs=4326)
        del x
        gc.collect()
        self.assertIsNotNone(reference())
        results = []
        def foreign():
            try:
                grid.metadata
            except CugeoRasterError as failure:
                results.append(failure.code)
            required, error = ct.c_size_t(), error_record()
            results.append(library().cugeo_raster_geolocation_grid_metadata(grid._handle, None, 0, ct.byref(required), ct.byref(error)))
            results.append(library().cugeo_raster_geolocation_grid_close(ct.byref(grid._handle), ct.byref(error)))
        thread = threading.Thread(target=foreign)
        thread.start(); thread.join()
        self.assertEqual(results, [1, 1, 1])
        self.assertTrue(grid._handle)
        grid.close(); grid.close()
        gc.collect()
        self.assertIsNone(reference())
        with self.assertRaises(CugeoRasterError) as failure:
            grid.metadata
        self.assertEqual(failure.exception.code, 1)

    def test_hostile_create_controls_preserve_the_error_record(self):
        error = error_record()
        error.code = 17
        before = bytes(error)
        output = ct.cast(ct.byref(error), ct.POINTER(ct.c_void_p))
        code = library().cugeo_raster_geolocation_grid_create(ct.POINTER(_GeolocationOptions)(), output, None, ct.byref(error))
        self.assertEqual(code, 1)
        self.assertEqual(bytes(error), before)

    def test_file_query_completion_is_uint32_and_preserves_guards(self):
        class Guard(ct.Structure):
            _fields_ = [(name, ct.c_uint32) for name in ("before", "complete", "after")]

        guard = Guard(0xA5A5A5A5, 0xA5A5A5A5, 0xA5A5A5A5)
        complete = ct.cast(ct.byref(guard, Guard.complete.offset), ct.POINTER(ct.c_uint32))
        error = error_record()
        code = library().cugeo_raster_file_warp_execution_query(None, complete, ct.byref(error))
        self.assertEqual((code, error.code), (1, 1))
        self.assertEqual((guard.before, guard.complete, guard.after), (0xA5A5A5A5, 0, 0xA5A5A5A5))
        with self.assertRaises(ct.ArgumentError):
            library().cugeo_raster_file_warp_execution_query(None, ct.byref(ct.c_uint8()), ct.byref(error))


if __name__ == "__main__":
    unittest.main()
