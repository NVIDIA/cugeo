# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import ctypes as ct
import unittest

import cugeo.raster
from cugeo.raster import _memory_resource as memory_resource


class MemoryResourcePythonTests(unittest.TestCase):
    def test_ctypes_records_match_frozen_lp64_sizes(self) -> None:
        self.assertEqual(ct.sizeof(memory_resource._MemoryResourceOptionsV1), 88)
        self.assertEqual(ct.sizeof(memory_resource._PreallocatedMemoryV1), 88)
        self.assertEqual(ct.sizeof(memory_resource._MemoryResourceInfoV1), 232)
        self.assertEqual(ct.sizeof(memory_resource._RmmResourceOptionsV1), 48)
        self.assertEqual(ct.sizeof(memory_resource._RmmResourceInfoV1), 184)
        self.assertEqual(ct.sizeof(memory_resource._MemoryAdmissionOptionsV1), 56)
        self.assertEqual(ct.sizeof(memory_resource._MemoryAdmissionInfoV1), 128)
        self.assertEqual(ct.sizeof(memory_resource._MemoryLeaseInfoV1), 56)

    def test_four_units_are_admitted_and_a_fifth_would_block(self) -> None:
        with cugeo.raster.cuda.MemoryAdmission(4 * 1024, 4) as admission:
            leases = [admission.try_admit(1024, 256) for _ in range(4)]
            self.assertTrue(all(lease is not None for lease in leases))
            self.assertIsNone(admission.try_admit(1024, 256))
            info = admission.info()
            self.assertEqual(info.current_bytes, 4 * 1024)
            self.assertEqual(info.peak_bytes, 4 * 1024)
            self.assertEqual(info.requested_bytes, 5 * 1024)
            self.assertEqual(info.acquired, 4)
            self.assertEqual(info.would_block, 1)
            for lease in leases:
                assert lease is not None
                lease.close()
            self.assertEqual(admission.info().current_bytes, 0)

            # Python creates a small wrapper object, but the native lease
            # handle itself comes from the admission's preallocated table.
            recycled = admission.try_admit(1024, 256)
            assert recycled is not None
            recycled_slot = recycled._handle.value
            recycled.close()
            recycled_again = admission.try_admit(1024, 256)
            assert recycled_again is not None
            self.assertEqual(recycled_again._handle.value, recycled_slot)
            recycled_again.close()

    def test_python_surface_has_no_callback_resource_constructor(self) -> None:
        self.assertFalse(hasattr(cugeo.raster.cuda.MemoryResource, "callbacks"))
        self.assertEqual(
            set(cugeo.raster.cuda.MemoryResourceKind),
            {
                cugeo.raster.cuda.MemoryResourceKind.PREALLOCATED,
                cugeo.raster.cuda.MemoryResourceKind.CUDA_ASYNC_POOL,
                cugeo.raster.cuda.MemoryResourceKind.RMM,
            },
        )

    def test_preallocated_rejects_non_native_allocation_before_binding(self) -> None:
        with self.assertRaises(TypeError):
            memory_resource.MemoryResource.preallocated(object(), record_capacity=1)

    def test_validation_rejects_non_power_of_two_alignment(self) -> None:
        with self.assertRaisesRegex(ValueError, "power of two"):
            cugeo.raster.cuda.MemoryAdmission(1024, 1).try_admit(1, 3)


if __name__ == "__main__":
    unittest.main()
