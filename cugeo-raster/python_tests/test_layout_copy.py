# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

import numpy as np

import cugeo.raster


def logical(array, layout):
    return array.transpose(1, 2, 0) if array.ndim == 3 else array[:, :, None]


def present(array, layout):
    if layout == "bip":
        return array.transpose(2, 0, 1)
    if layout == "bil":
        return array.transpose(0, 2, 1).copy().transpose(1, 0, 2)
    return array.transpose(2, 0, 1).copy()


class LayoutCopyTests(unittest.TestCase):
    def test_public_ctypes_records_have_frozen_lp64_sizes(self):
        import ctypes as ct

        from cugeo.raster import _core

        self.assertEqual(ct.sizeof(_core._LayoutCopyIoV1), 192)
        self.assertEqual(ct.sizeof(_core._LayoutCopyReceiptV1), 144)
        self.assertEqual(ct.sizeof(_core._PreparedLayoutCopyOptionsV1), 64)
        self.assertEqual(ct.sizeof(_core._PreparedLayoutCopyMemoryV1), 152)
        self.assertEqual(ct.sizeof(_core._PreparedLayoutCopyReceiptV1), 240)

    def test_prepared_threaded_owner_is_exact_reusable_and_preserves_identity(self):
        canonical = np.arange(11 * 263 * 3, dtype=np.uint16).reshape(11, 263, 3).transpose(2, 0, 1)
        template = np.full((3, 11, 263), 0xDEAD, dtype=np.uint16)
        memory = cugeo.raster.lowlevel.PreparedLayoutCopy.memory_info(
            canonical,
            template,


            policy="require-threaded",
            max_workers=2,
            parallel_threshold_bytes=0,
        )
        self.assertEqual(
            memory.route,
            cugeo.raster.diagnostics.PreparedLayoutCopyRoute.PERSISTENT_WORKERS,
        )
        self.assertEqual(memory.worker_count, 2)
        self.assertEqual(memory.worker_thread_count, 1)
        self.assertEqual(memory.worker_stack_count, 1)
        self.assertEqual(memory.queue_requested_bytes, 0)
        self.assertEqual(memory.retained_allocation_count, 3)
        self.assertTrue(memory.requested_byte_accounting_is_exact)
        self.assertFalse(memory.allocator_bytes_are_exact)
        self.assertFalse(memory.allocator_bytes_are_measured)
        self.assertEqual(
            memory.minimum_memory_budget_bytes,
            memory.total_retained_host_requested_bytes,
        )

        sentinel = template.copy()
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            cugeo.raster.lowlevel.PreparedLayoutCopy(
                canonical,
                template,


                policy="require-threaded",
                max_workers=2,
                parallel_threshold_bytes=0,
                memory_budget_bytes=memory.minimum_memory_budget_bytes - 1,
            )
        np.testing.assert_array_equal(template, sentinel)

        with cugeo.raster.lowlevel.PreparedLayoutCopy(
            canonical,
            template,


            policy="require-threaded",
            max_workers=2,
            parallel_threshold_bytes=0,
            memory_budget_bytes=memory.minimum_memory_budget_bytes,
        ) as prepared:
            for offset in (0, 97):
                source = (canonical + offset).astype(np.uint16)
                destination = np.full_like(template, 0xDEAD)
                result = prepared.execute(source, destination)
                self.assertIs(result.array, destination)
                np.testing.assert_array_equal(
                    destination, source
                )
                receipt = result.receipt
                self.assertEqual(
                    receipt.route,
                    cugeo.raster.diagnostics.PreparedLayoutCopyRoute.PERSISTENT_WORKERS,
                )
                self.assertEqual(receipt.worker_count, 2)
                self.assertEqual(receipt.copy.path, "host-bip-to-bsq-c3")
                self.assertEqual(receipt.execution_allocation_count, 0)
                self.assertEqual(receipt.execution_allocated_bytes, 0)
                self.assertEqual(
                    receipt.retained_host_high_water_bytes,
                    memory.total_retained_host_requested_bytes,
                )
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            prepared.execute(canonical, template)

    def test_prepared_auto_serial_fallback_and_float_payload_bits(self):
        source_owner = np.zeros(10, dtype=np.uint8)
        source = np.ndarray(
            (2, 2, 2), dtype=np.uint8, buffer=source_owner, strides=(2, 3, 4)
        )
        source[...] = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
        destination_owner = np.full(16, 0xCC, dtype=np.uint8)
        destination = np.ndarray(
            (2, 2, 2),
            dtype=np.uint8,
            buffer=destination_owner,
            strides=(8, 2, 5),
        )
        with cugeo.raster.lowlevel.PreparedLayoutCopy(
            source,
            destination,


            policy="auto",
            parallel_threshold_bytes=0,
        ) as prepared:
            self.assertEqual(
                prepared.memory.route,
                cugeo.raster.diagnostics.PreparedLayoutCopyRoute.SERIAL,
            )
            result = prepared.execute(source, destination)
            self.assertEqual(
                result.receipt.route,
                cugeo.raster.diagnostics.PreparedLayoutCopyRoute.SERIAL,
            )
            np.testing.assert_array_equal(destination, source)
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            cugeo.raster.lowlevel.PreparedLayoutCopy(
                source,
                destination,


                policy="require-threaded",
                max_workers=2,
                parallel_threshold_bytes=0,
            )

        bits = np.array(
            [
                0,
                0x80000000,
                0x7FC01234,
                0xFFC0ABCD,
                0x3F800000,
                0xC0200000,
                0x7FA04321,
                0xFF800000,
                0x7F800000,
                1,
                0x80000001,
                0x42280000,
            ],
            dtype=np.uint32,
        )
        floats = bits.view(np.float32).reshape(2, 2, 3).transpose(2, 0, 1)
        output = np.zeros((3, 2, 2), dtype=np.float32)
        with cugeo.raster.lowlevel.PreparedLayoutCopy(
            floats,
            output,
            policy="require-threaded",
            max_workers=2,
            parallel_threshold_bytes=0,
        ) as prepared:
            prepared.execute(floats, output)
        np.testing.assert_array_equal(
            output.view(np.uint32), floats.view(np.uint32)
        )

    def test_all_dtypes_layout_directions_and_special_band_counts(self):
        for dtype in (np.uint8, np.uint16, np.float32):
            for bands in (1, 2, 3, 4, 5, 8):
                canonical = np.arange(3 * 4 * bands, dtype=dtype).reshape(3, 4, bands)
                for source_layout, destination_layout in (
                    ("bip", "bsq"),
                    ("bsq", "bip"),
                ):
                    with self.subTest(
                        dtype=dtype,
                        bands=bands,
                        source=source_layout,
                        destination=destination_layout,
                    ):
                        source = present(canonical, source_layout)
                        result = cugeo.raster.lowlevel.copy_layout(
                            source,

                            out=present(np.empty_like(canonical), destination_layout),
                        )
                        np.testing.assert_array_equal(
                            logical(result.array, destination_layout), canonical
                        )
                        receipt = result.receipt
                        self.assertEqual(receipt.logical_bytes, canonical.nbytes)
                        self.assertEqual(receipt.output_bytes, canonical.nbytes)
                        self.assertEqual(receipt.copy_bytes, canonical.nbytes)
                        self.assertEqual(receipt.allocation_count, 0)
                        self.assertEqual(receipt.allocated_bytes, 0)
                        self.assertEqual(receipt.backend, "host")
                        self.assertEqual(receipt.source_residency, "host")
                        self.assertEqual(receipt.destination_residency, "host")
                        self.assertEqual(receipt.host_to_device_transfer_bytes, 0)
                        self.assertEqual(receipt.device_to_host_transfer_bytes, 0)
                        self.assertEqual(receipt.device_to_device_copy_bytes, 0)

    def test_caller_owned_pitched_output_wins_without_allocation(self):
        canonical = np.arange(3 * 4 * 3, dtype=np.uint16).reshape(3, 4, 3)
        source_owner = np.full((3, 7, 3), 65535, dtype=np.uint16)
        source = source_owner[:, :4, :].transpose(2, 0, 1)
        source[...] = canonical.transpose(2, 0, 1)
        destination_owner = np.full((3, 3, 7), 65535, dtype=np.uint16)
        destination = destination_owner[:, :, :4]
        result = cugeo.raster.lowlevel.copy_layout(
            source,


            out=destination,
        )
        self.assertIs(result.array, destination)
        np.testing.assert_array_equal(logical(destination, "bsq"), canonical)
        self.assertEqual(result.receipt.source_layout, "pitched-bip")
        self.assertEqual(result.receipt.destination_layout, "pitched-bsq")
        self.assertEqual(result.receipt.path, "host-bip-to-bsq-c3")
        self.assertEqual(result.receipt.conversion_bytes, canonical.nbytes)
        self.assertEqual(result.receipt.allocation_count, 0)
        self.assertEqual(result.receipt.allocated_bytes, 0)
        self.assertTrue(np.all(destination_owner[:, :, 4:] == 65535))

    def test_direct_copy_reports_zero_layout_conversion(self):
        source = np.arange(24, dtype=np.uint8).reshape(2, 3, 4)
        destination = np.full_like(source, 255)
        result = cugeo.raster.lowlevel.copy_layout(
            source,


            out=destination,
        )
        np.testing.assert_array_equal(destination, source)
        self.assertEqual(result.receipt.path, "host-direct-copy")
        self.assertEqual(result.receipt.copy_bytes, source.nbytes)
        self.assertEqual(result.receipt.conversion_bytes, 0)

    def test_float_bits_and_generic_positive_strides_are_preserved(self):
        bits = np.array(
            [0, 0x80000000, 0x7FC01234, 0xFFC0ABCD, 0x3F800000, 0xC0200000],
            dtype=np.uint32,
        )
        source = bits.view(np.float32).reshape(1, 2, 3).transpose(2, 0, 1)
        converted = cugeo.raster.lowlevel.copy_layout(
            source
        ).array
        np.testing.assert_array_equal(
            converted.view(np.uint32), source.view(np.uint32)
        )

        source_owner = np.zeros(10, dtype=np.uint8)
        source_view = np.ndarray(
            (2, 2, 2), dtype=np.uint8, buffer=source_owner, strides=(2, 3, 4)
        )
        source_view[...] = np.arange(8, dtype=np.uint8).reshape(2, 2, 2)
        destination_owner = np.full(16, 0xCC, dtype=np.uint8)
        destination_view = np.ndarray(
            (2, 2, 2),
            dtype=np.uint8,
            buffer=destination_owner,
            strides=(8, 2, 5),
        )
        result = cugeo.raster.lowlevel.copy_layout(
            source_view,


            out=destination_view,
        )
        np.testing.assert_array_equal(destination_view, source_view)
        self.assertEqual(result.receipt.source_layout, "general-strided")
        self.assertEqual(result.receipt.destination_layout, "general-strided")
        self.assertEqual(result.receipt.path, "host-generic-strided")

    def test_invalid_inputs_are_rejected_before_output_mutation(self):
        source = np.arange(24, dtype=np.uint8).reshape(2, 4, 3).transpose(2, 0, 1)
        destination = np.full((3, 2, 4), 0xA5, dtype=np.uint8)
        before = destination.copy()
        bad_cases = [
            lambda: cugeo.raster.lowlevel.copy_layout(
                source,


                out=np.full((3, 2, 3), 0xA5, dtype=np.uint8),
            ),
            lambda: cugeo.raster.lowlevel.copy_layout(
                source,


                out=np.full((3, 2, 4), 0xA5, dtype=np.uint16),
            ),
            lambda: cugeo.raster.lowlevel.copy_layout(
                source[:, ::-1, :],


                out=destination,
            ),
            lambda: cugeo.raster.lowlevel.copy_layout(
                source,


                out=np.broadcast_to(np.zeros((1,), dtype=np.uint8), (3, 2, 4)),
            ),
            lambda: cugeo.raster.lowlevel.copy_layout(
                [[1, 2]]
            ),
        ]
        for invoke in bad_cases:
            with self.assertRaises((TypeError, ValueError, cugeo.raster.CugeoRasterError)):
                invoke()
            np.testing.assert_array_equal(destination, before)


if __name__ == "__main__":
    unittest.main()
