# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier native policies, descriptors and host boolean conversion."""

import ctypes as ct
import unittest

import numpy as np

from cugeo.raster import _core
from cugeo.raster._ffi.facade import capabilities, library
from cugeo.raster._ffi.structures import _ValidityIo
from python_tests.sampling_policy_support import check_boolean_layouts, convert, fixtures, options, run_case


class SamplingPolicies(unittest.TestCase):
    def test_affine_pixels_status_validity_and_preservation(self):
        for case in fixtures():
            if case["reproject"]:
                continue
            for preserve in (False, True):
                for layout in ("packed", "generic"):
                    with self.subTest(case=case["name"], preserve=preserve, layout=layout):
                        run_case(self, case, preserve, layout)

    def test_reproject_pixels_status_validity_and_preservation(self):
        if not capabilities()["cugeo_proj"]:
            self.skipTest("requires cugeo_proj build")
        for case in fixtures():
            if not case["reproject"]:
                continue
            for preserve in (False, True):
                with self.subTest(case=case["name"], preserve=preserve):
                    run_case(self, case, preserve, "generic", reproject=True)

    def test_tile_origins(self):
        for case in fixtures():
            if not case["reproject"] and case["dtype"] == "uint16" and case["method"] == "bilinear":
                for preserve in (False, True):
                    with self.subTest(case=case["name"], preserve=preserve):
                        run_case(self, case, preserve, "generic", origin=(1, 1))

    def test_plan_explanation_reports_selected_policies(self):
        lib = library()
        for method in ("nearest", "bilinear"):
            case = next(c for c in fixtures() if not c["reproject"] and c["method"] == method)
            for nodata, nodata_name in ((0, "any-band"), (1, "all-bands")):
                for invalid, invalid_name in ((0, "fill"), (1, "preserve")):
                    with self.subTest(method=method, nodata=nodata, invalid=invalid):
                        opts = options(case, invalid)
                        opts.nodata_policy = nodata
                        plan, error = ct.c_void_p(), _core._error()
                        self.assertEqual(lib.cugeo_raster_plan_create(ct.byref(opts), ct.byref(plan), ct.byref(error)), 0)
                        try:
                            explanation = _core._json_call(lib.cugeo_raster_plan_explain, plan)
                            self.assertEqual(explanation["nodata_policy"], nodata_name)
                            self.assertEqual(explanation["invalid_output_policy"], invalid_name)
                            self.assertEqual(explanation["interpolation"], method)
                            self.assertEqual(explanation["bilinear_validity"], "mapped-pixel-valid-normalized-neighbors")
                        finally:
                            self.assertEqual(lib.cugeo_raster_plan_close_v1(ct.byref(plan), ct.byref(error)), 0)

    def test_invalid_policy_enums_and_descriptor_size(self):
        lib = library()
        for reproject in (False, True):
            if reproject and not capabilities()["cugeo_proj"]:
                continue
            create = lib.cugeo_raster_reproject_plan_create if reproject else lib.cugeo_raster_plan_create
            for field, value in (("nodata_policy", 2), ("invalid_output_policy", 2),
                                 ("nodata_policy", 0xFFFFFFFF), ("invalid_output_policy", 0xFFFFFFFF),
                                 ("abi_size", 128 if not reproject else 200)):
                opts = options(next(case for case in fixtures() if case["reproject"] == reproject), reproject=reproject)
                setattr(opts, field, value)
                output, error = ct.c_void_p(1), _core._error()
                with self.subTest(reproject=reproject, field=field, value=value):
                    arguments = (ct.byref(opts), 0, 0, None) if reproject else (ct.byref(opts),)
                    self.assertEqual(create(*arguments, ct.byref(output), ct.byref(error)), 1)
                    self.assertIsNone(output.value)

    def test_boolean_roundtrip_strides_tails_and_capacity(self):
        for shape in ((1, 1), (3, 3), (2, 8), (3, 11)):
            for transposed in (False, True):
                expected = np.arange(np.prod(shape)).reshape(shape) % 3 != 0
                backing = np.full((shape[0] * 2, shape[1] * 3), 19, np.uint8)
                field = backing[::2, ::3]
                if transposed:
                    field = field.T
                    expected = expected.T
                field[:] = expected * 7
                bits = np.full((field.size + 7) // 8, 0xA5, np.uint8)
                convert(field, bits, 0)
                oracle = np.packbits(expected.ravel(), bitorder="little")
                if field.size % 8:
                    mask = (1 << (field.size % 8)) - 1
                    oracle[-1] |= 0xA5 & ~mask
                np.testing.assert_array_equal(bits, oracle)
                field[:] = 99
                convert(field, bits, 1)
                np.testing.assert_array_equal(field, expected)
                np.testing.assert_array_equal(backing[1::2], 19)
                for field_name, bad, code in (("extent_bytes", 0, 3), ("bitmap_bytes", bits.size - 1, 3),
                                        ("row_stride_bytes", 0, 1), ("pixel_stride_bytes", 0, 1),
                                        ("width", 0, 1), ("height", 0, 1), ("direction", 2, 1),
                                        ("residency", 99, 1), ("reserved", 1, 1),
                                        ("cuda_context", 1, 1), ("stream", 1, 1),
                                        ("width", ct.c_size_t(-1).value, 3),
                                        ("extent_bytes", ct.c_size_t(-1).value, 3),
                                        ("bitmap_bytes", ct.c_size_t(-1).value, 3),
                                        ("abi_size", 0, 1), ("abi_size", ct.sizeof(_ValidityIo) - 1, 1),
                                        ("booleans", None, 3), ("bitmap", None, 3)):
                    io = _ValidityIo(ct.sizeof(_ValidityIo), 0, 1, 0,
                        field.ctypes.data_as(ct.POINTER(ct.c_uint8)), backing.nbytes,
                        field.shape[1], field.shape[0], *field.strides,
                        bits.ctypes.data_as(ct.POINTER(ct.c_uint8)), bits.nbytes, 0, 0)
                    setattr(io, field_name, bad)
                    before = backing.copy(), bits.copy()
                    error = _core._error()
                    with self.subTest(shape=shape, field=field_name):
                        self.assertEqual(library().cugeo_raster_validity_convert(ct.byref(io), ct.byref(error)), code)
                        self.assertEqual(error.code, code)
                        np.testing.assert_array_equal(backing, before[0])
                        np.testing.assert_array_equal(bits, before[1])

    def test_boolean_adapter_general_disjoint_strides_and_read_aliases(self):
        check_boolean_layouts(self)

    def test_pinned_generator(self):
        import json
        from scripts.generate_sampling_policies import OUTPUT, check_fixture, generate
        check_fixture(generate(), json.loads(OUTPUT.read_text()))

    def test_boolean_adapter_null_descriptor(self):
        error = _core._error()
        self.assertEqual(library().cugeo_raster_validity_convert(None, ct.byref(error)), 1)
        self.assertEqual(error.code, 1)

    def test_boolean_adapter_record_identity(self):
        self.assertEqual(_ValidityIo.__module__, "cugeo.raster._core")
