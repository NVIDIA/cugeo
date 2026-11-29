# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes as ct
import csv
import pathlib
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster import _core


class CompositeAbiLayoutTests(unittest.TestCase):
    def test_python_descriptors_match_frozen_c_abi_sizes(self):
        self.assertEqual(ct.sizeof(_core._ReducerOptionsV1), 120)
        self.assertEqual(ct.sizeof(_core._CompositeOptionsV1), 168)
        self.assertEqual(ct.sizeof(_core._CompositeTileV1), 72)
        self.assertEqual(ct.sizeof(_core._CompositeCandidateV1), 232)
        self.assertEqual(ct.sizeof(_core._CompositeOutputV1), 296)
        self.assertEqual(ct.sizeof(_core._CompositeComputeReceiptV2), 456)
        self.assertEqual(cugeo.raster.diagnostics.CandidateStatus.COORDINATE_FAILURE, 4)
        self.assertEqual(cugeo.raster.diagnostics.CompositePixelStatus.COORDINATE_FAILURE, 19)


class CompositeHostTests(unittest.TestCase):
    def test_first_valid_borrows_positive_strides_and_writes_strided_output(self):
        reducer = cugeo.raster.Reducer.first_valid(fill=65535, provenance=True)
        plan = cugeo.raster.TemporalComposite(
            (1, 3), bands=2, dtype=np.uint16, reducer=reducer
        )
        source_storage = np.full((1, 3, 4), 60000, dtype=np.uint16)
        first = source_storage[:, :, ::2].transpose(2, 0, 1)
        first[...] = np.array([[[10, 100], [20, 200], [30, 300]]]).transpose(2, 0, 1)
        second = np.array([[[1, 2], [3, 4], [5, 6]]], dtype=np.uint16).transpose(2, 0, 1)
        with plan.host_session() as session:
            session.accumulate(
                first,
                validity=np.array([[True, False, True]]),
                scene_id=101,
                timestamp=1000,
            )
            session.accumulate(second, scene_id=102, timestamp=900)

            destination_storage = np.full((1, 3, 4), 777, dtype=np.uint16)
            destination = destination_storage[:, :, ::2].transpose(2, 0, 1)
            validity = np.array([0b11111000], dtype=np.uint8)
            status = np.full((1, 3), 99, dtype=np.uint8)
            count = np.full((1, 3), 99, dtype=np.uint64)
            scene_id = np.zeros((1, 3), dtype=np.uint64)
            timestamp = np.zeros((1, 3), dtype=np.int64)
            ordinal = np.zeros((1, 3), dtype=np.uint64)
            result = session.finalize_into(
                destination,
                validity,
                status,
                count,
                scene_id=scene_id,
                timestamp=timestamp,
                scene_ordinal=ordinal,
            )
            dispatch = session.receipt_v2()

        np.testing.assert_array_equal(
            result.data, np.array([[[10, 100], [3, 4], [30, 300]]], dtype=np.uint16).transpose(2, 0, 1)
        )
        np.testing.assert_array_equal(destination_storage[:, :, 1::2], 777)
        self.assertEqual(int(validity[0]), 0xFF)  # unused high bits are preserved
        np.testing.assert_array_equal(status, 0)
        np.testing.assert_array_equal(count, [[2, 1, 2]])
        np.testing.assert_array_equal(scene_id, [[101, 102, 101]])
        np.testing.assert_array_equal(ordinal, [[0, 1, 0]])
        self.assertEqual(result.receipt["candidate_submissions"], 2)
        self.assertFalse(plan.explain()["scene_cube"])
        dispatch_plan = plan.dispatch_plan()
        self.assertEqual(dispatch_plan["schema_version"], 2)
        self.assertEqual(dispatch_plan["backend"], "deferred")
        self.assertEqual(dispatch_plan["phase"], "plan")
        self.assertIsNone(dispatch_plan["last_source"])
        self.assertIsNone(dispatch_plan["destination"])
        self.assertEqual(dispatch_plan["layout_conversion_bytes"], 0)
        self.assertEqual(dispatch["schema_version"], 2)
        self.assertEqual(dispatch["last_source"]["layout"], "tightly-packed-bip")
        self.assertEqual(dispatch["destination"]["layout"], "general-strided")
        self.assertEqual(dispatch["layout_conversion_bytes"], 0)
        self.assertEqual(dispatch["copy_bytes"], 0)
        self.assertTrue(dispatch["timing"]["completion_observed"])

    def test_float64_mean_output_and_fixture_rounding(self):
        reducer = cugeo.raster.Reducer.mean(fill=255, output="float64")
        plan = cugeo.raster.TemporalComposite(
            (1, 2), bands=1, dtype=np.uint8, reducer=reducer
        )
        with plan.host_session() as session:
            session.accumulate(np.array([[0, 1]], dtype=np.uint8), scene_id=1)
            session.accumulate(np.array([[1, 2]], dtype=np.uint8), scene_id=2)
            result = session.finalize()
            dispatch = session.receipt_v2()
        self.assertEqual(result.data.dtype, np.dtype(np.float64))
        np.testing.assert_array_equal(result.data, [[0.5, 1.5]])
        self.assertEqual(dispatch["destination"]["layout"], "single-band-packed")
        self.assertEqual(dispatch["layout_conversion_bytes"], 0)
        self.assertEqual(dispatch["copy_bytes"], result.data.nbytes)
        self.assertGreater(dispatch["semantic_conversion"]["native_to_f64_input_bytes"], 0)
        self.assertGreater(dispatch["semantic_conversion"]["native_to_f64_output_bytes"], 0)
        self.assertEqual(dispatch["memory"]["library_allocation_count"], 1)
        self.assertEqual(dispatch["memory"]["library_allocated_bytes"], result.data.nbytes)

        fixture_path = (
            pathlib.Path(__file__).parents[1]
            / "tests"
            / "data"
            / "composite"
            / "u8_conversion.csv"
        )
        with fixture_path.open(newline="") as fixture:
            rows = list(csv.DictReader(line for line in fixture if not line.startswith("#")))
        observations = [tuple(int(value) for value in row["values"].split("|")) for row in rows]
        first = np.array([[values[0] for values in observations]], dtype=np.uint8)
        second = np.array([[values[1] for values in observations]], dtype=np.uint8)

        for constructor, column in (
            (cugeo.raster.Reducer.sum, "final_sum_u8"),
            (cugeo.raster.Reducer.mean, "final_mean_u8"),
        ):
            native = constructor(fill=255, output="native")
            native_plan = cugeo.raster.TemporalComposite(
                (1, len(rows)), bands=1, dtype=np.uint8, reducer=native
            )
            with native_plan.host_session() as session:
                session.accumulate(first, scene_id=1)
                session.accumulate(second, scene_id=2)
                result = session.finalize()
            expected = np.array(
                [[int(row[column]) for row in rows]], dtype=np.uint8
            )
            np.testing.assert_array_equal(result.data, expected)

    def test_bad_candidate_and_output_leave_session_and_buffers_reusable(self):
        reducer = cugeo.raster.Reducer.first_valid(fill=9)
        plan = cugeo.raster.TemporalComposite(
            (1, 2), bands=1, dtype=np.uint16, reducer=reducer
        )
        with plan.host_session() as session:
            with self.assertRaises(ValueError):
                session.accumulate(np.array([[1]], dtype=np.uint16), scene_id=1)
            self.assertEqual(session.receipt()["candidate_submissions"], 0)
            session.accumulate(np.array([[4, 5]], dtype=np.uint16), scene_id=1)

            destination = np.full((1, 2), 123, dtype=np.uint16)
            validity = np.array([0xAA], dtype=np.uint8)
            status = np.full((1, 2), 77, dtype=np.uint8)
            count = np.full((1, 2), 88, dtype=np.uint64)
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                session.finalize_into(
                    destination,
                    validity,
                    status,
                    count,
                    scene_id=np.zeros((1, 2), dtype=np.uint64),
                )
            np.testing.assert_array_equal(destination, 123)
            self.assertEqual(int(validity[0]), 0xAA)
            np.testing.assert_array_equal(status, 77)
            np.testing.assert_array_equal(count, 88)
            result = session.finalize_into(destination, validity, status, count)
        np.testing.assert_array_equal(result.data, [[4, 5]])

    def test_order_replay_and_lifecycle_errors_are_explicit(self):
        reducer = cugeo.raster.Reducer.medoid(fill=0)
        plan = cugeo.raster.TemporalComposite(
            (1, 1), bands=1, dtype=np.uint16, reducer=reducer
        )
        first = np.array([[2]], dtype=np.uint16)
        second = np.array([[8]], dtype=np.uint16)
        session = plan.host_session()
        session.accumulate(first, scene_id=10, ordinal=0)
        session.accumulate(second, scene_id=20, ordinal=1)
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            session.accumulate(second, scene_id=30, ordinal=1)
        session.next_pass()
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            session.accumulate(second, scene_id=20, ordinal=1)
        session.accumulate(first, scene_id=10, ordinal=0)
        session.accumulate(second, scene_id=20, ordinal=1)
        result = session.finalize()
        np.testing.assert_array_equal(result.data, [[2]])
        with self.assertRaises(cugeo.raster.CugeoRasterError):
            session.accumulate(first, scene_id=30)
        session.close()

    def test_best_pixel_requires_declared_qa_score_and_metric(self):
        reducer = cugeo.raster.Reducer.best_pixel(fill=0, quality="max")
        plan = cugeo.raster.TemporalComposite(
            (1, 1), bands=1, dtype=np.uint16, reducer=reducer
        )
        with plan.host_session() as session:
            with self.assertRaises(cugeo.raster.CugeoRasterError):
                session.accumulate(
                    np.array([[1]], dtype=np.uint16),
                    quality=np.array([[1.0]], dtype=np.float64),
                    scene_id=1,
                )
            self.assertEqual(session.receipt()["candidate_submissions"], 0)
            session.accumulate(
                np.array([[1]], dtype=np.uint16),
                qa_class=np.array([[0]], dtype=np.uint32),
                score=np.array([[1.0]], dtype=np.float64),
                metric=np.array([[0.0]], dtype=np.float64),
                scene_id=1,
            )
            result = session.finalize()
        np.testing.assert_array_equal(result.data, [[1]])

    def test_retained_upstream_status_uses_composite_output_codes(self):
        reducer = cugeo.raster.Reducer.first_valid(fill=99)
        plan = cugeo.raster.TemporalComposite(
            (1, 1), bands=1, dtype=np.uint16, reducer=reducer
        )
        with plan.host_session() as session:
            session.accumulate(
                np.array([[5]], dtype=np.uint16),
                status=np.array(
                    [[cugeo.raster.diagnostics.CandidateStatus.COORDINATE_FAILURE]], dtype=np.uint8
                ),
                scene_id=1,
            )
            result = session.finalize()
        np.testing.assert_array_equal(result.data, [[99]])
        np.testing.assert_array_equal(
            result.status, [[cugeo.raster.diagnostics.CompositePixelStatus.COORDINATE_FAILURE]]
        )
        self.assertEqual(result.receipt["output_no_observations"], 1)
        self.assertEqual(result.receipt["output_numerical_failures"], 0)

    def test_reiterable_compose_replays_without_materializing_a_cube(self):
        observations = [
            {"data": np.array([[1]], dtype=np.uint8), "scene_id": 1},
            {"data": np.array([[5]], dtype=np.uint8), "scene_id": 2},
            {"data": np.array([[9]], dtype=np.uint8), "scene_id": 3},
        ]
        reducer = cugeo.raster.Reducer.exact_quantile(
            quantile=0.5, output="float64", selected_key=True
        )
        plan = cugeo.raster.TemporalComposite(
            (1, 1), bands=1, dtype=np.uint8, reducer=reducer
        )
        result = plan.compose(observations)
        np.testing.assert_array_equal(result.data, [[5.0]])
        np.testing.assert_array_equal(result.selected_key, [[5.0]])
        self.assertEqual(result.receipt["required_passes"], 2)
        self.assertEqual(result.receipt["replay_candidates"], 3)


if __name__ == "__main__":
    unittest.main()
