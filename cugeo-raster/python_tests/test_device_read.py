# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from cugeo.raster.windows import Window as _WindowValue

import ctypes as ct
import unittest

import cugeo.raster
from cugeo.raster.io import _nvtiff_abi, _nvtiff_convert, nvtiff


class _DeviceArray:
    def __init__(self, pointer=0x1000, *, stream=123, read_only=False):
        self.__cuda_array_interface__ = {
            "version": 3,
            "shape": (3, 2, 3),
            "typestr": "<u2",
            "data": (pointer, read_only),
            "strides": (2, 32, 6),
            "stream": stream,
        }


class DeviceReadPythonTests(unittest.TestCase):
    def test_ctypes_layouts_match_the_frozen_lp64_abi(self):
        expected = {
            _nvtiff_abi._BackendPolicyV1: 56,
            _nvtiff_abi._DestinationSpecV1: 104,
            _nvtiff_abi._RequestSpecV1: 200,
            _nvtiff_abi._RequestV1: 168,
            _nvtiff_abi._ResultV1: 120,
            _nvtiff_abi._PlanInfoV1: 120,
            _nvtiff_abi._PrepareOptionsV1: 64,
            _nvtiff_abi._PrepareReceiptV1: 616,
            _nvtiff_abi._PoolMemberV1: 64,
            _nvtiff_abi._PoolOptionsV1: 80,
            _nvtiff_abi._PoolInfoV1: 200,
            _nvtiff_abi._PoolReceiptV1: 96,
            _nvtiff_abi._ReceiptV1: 784,
        }
        self.assertEqual(
            {descriptor: ct.sizeof(descriptor) for descriptor in expected}, expected
        )

    def test_status_discriminants_are_exact_and_richer_than_success_failure(self):
        self.assertEqual(
            [status.value for status in nvtiff.DeviceReadStatus], list(range(10))
        )
        self.assertEqual(nvtiff.DeviceReadStatus.WOULD_BLOCK, 7)
        self.assertEqual(nvtiff.DeviceReadStatus.DECODE_FAILED, 9)

    def test_submission_error_retains_complete_ordered_results(self):
        results = tuple(
            nvtiff.DeviceReadResult(
                41 + index,
                index,
                (index, index + 1, 3, 2),
                nvtiff.DeviceReadStatus.CAPACITY_EXHAUSTED,
                36,
                17,
            )
            for index in range(2)
        )
        error = nvtiff.DeviceReadSubmissionError("capacity exhausted", results)
        self.assertIsInstance(error, cugeo.raster.CugeoRasterError)
        self.assertEqual(error.results, results)
        self.assertEqual(
            [result.request_id for result in error.results],
            [41, 42],
        )
        self.assertEqual(
            [result.raw_backend_status for result in error.results],
            [17, 17],
        )

    def test_destination_spec_freezes_pitched_bip_without_a_pointer(self):
        destination = _DeviceArray()
        spec = nvtiff.DeviceReadDestinationSpec.from_array(destination)
        self.assertEqual(
            spec,
            nvtiff.DeviceReadDestinationSpec(
                3, 2, 3, "uint16", 32, 6, 2, 50, "cuda-device"
            ),
        )
        self.assertNotIn("data", spec.__slots__)
        request = nvtiff.DeviceReadRequest(41, _WindowValue(1, 2, 3, 2), destination)
        self.assertEqual(request.specification().request_id, 41)

    def test_destination_validation_is_whole_array_friendly(self):
        with self.assertRaisesRegex(ValueError, "read-only"):
            nvtiff.DeviceReadDestinationSpec.from_array(_DeviceArray(read_only=True))
        self.assertEqual(_nvtiff_convert._stream(2), (2, 2))
        with self.assertRaisesRegex(ValueError, "CUDA stream"):
            _nvtiff_convert._stream(type("StreamOwner", (), {"ptr": -1})())
        with self.assertRaises(cugeo.raster.UnsupportedError):
            _nvtiff_convert._window(cugeo.raster.windows.Window(0, 0, 0, 2))

    def test_device_read_names_remain_in_advanced_backend_namespace(self):
        self.assertIn("DeviceReadPlan", nvtiff.__all__)
        self.assertIn("DeviceReadPool", nvtiff.__all__)
        self.assertIn("DeviceReadSubmissionError", nvtiff.__all__)
        self.assertNotIn("DeviceReadPlan", cugeo.raster.__all__)
        self.assertFalse(hasattr(cugeo.raster, "DeviceReadPlan"))
        self.assertFalse(hasattr(cugeo.raster, "DeviceReadSubmissionError"))

    def test_execution_retains_stream_and_resource_owners_independently(self):
        prepared = object()
        owners = tuple(object() for _ in range(5))
        execution = nvtiff.DeviceReadExecution(
            ct.c_void_p(), prepared, owners, (), (), object(), None
        )
        self.assertIs(execution._prepared, prepared)
        self.assertEqual(
            (
                execution._plan,
                execution._stream_owner,
                execution._device_resource,
                execution._pinned_resource,
                execution._admission,
            ),
            owners,
        )

    def test_pool_policy_has_no_implicit_default_and_receipt_is_typed(self):
        self.assertEqual(
            list(nvtiff.DeviceReadPoolPolicy),
            [nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN],
        )
        receipt = nvtiff.DeviceReadPoolReceipt(
            nvtiff.DeviceReadPoolPolicy.EXPLICIT_ROUND_ROBIN,
            False,
            1,
            2,
            123,
            4096,
            3072,
            1024,
        )
        self.assertFalse(receipt.default_selection)
        self.assertEqual(receipt.decoder_index, 1)


if __name__ == "__main__":
    unittest.main()
