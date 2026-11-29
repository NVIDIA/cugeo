# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Merge-tier resolution, execution and record contracts."""

import json
import math
import pathlib
import re
import unittest

import numpy as np

import cugeo.proj
from cugeo.proj import Resolution, RowFailure, RowStatus, Transformer
from python_tests.runtime_proj import PJ_COORD, runtime_proj


A = 6378137.0
B = A * (1.0 - 1.0 / 298.257223563)


class TestResolution(unittest.TestCase):
    def test_host_masks_intersect_explicit_validity_for_every_ordinate(self):
        for source, target, always_xy, point in (
            (4326, 32631, True, (3.0, 45.0)),
            (4326, 32631, False, (45.0, 3.0)),
            (4979, 4978, True, (3.0, 45.0, 20.0)),
        ):
            with Transformer.from_crs(source, target, always_xy=always_xy) as transformer:
                plain = [np.full(14, value)[::2] for value in point]
                plain[0][-1] = np.nan
                axes_cases = [(axis,) for axis in range(len(point))]
                axes_cases.append(tuple(range(len(point))))
                for masked_axes in axes_cases:
                    masked = list(plain)
                    combined = np.ones(7, dtype=bool)
                    for axis in masked_axes:
                        mask = np.zeros(14, dtype=bool)[::2]
                        mask[axis + 1] = True
                        masked[axis] = np.ma.array(plain[axis], mask=mask)
                        combined[axis + 1] = False
                    for explicit in (None, np.array([True, False, True, True, False, True, True])):
                        with self.subTest(
                            source=source, always_xy=always_xy,
                            axes=masked_axes, explicit=explicit is not None,
                        ):
                            expected_validity = combined.copy()
                            if explicit is not None:
                                explicit.flags.writeable = False
                                expected_validity[1] = False
                                expected_validity[4] = False
                            control = transformer.transform(
                                *plain, validity=expected_validity,
                                return_status=True, return_failures=True,
                            )
                            result = transformer.transform(
                                *masked, validity=explicit,
                                return_status=True, return_failures=True,
                            )
                            statuses = np.full(7, RowStatus.OK)
                            statuses[~expected_validity] = RowStatus.NULL_INPUT
                            statuses[-1] = RowStatus.INVALID_INPUT
                            np.testing.assert_array_equal(result[-2], statuses)
                            np.testing.assert_array_equal(result[-2], control[-2])
                            np.testing.assert_array_equal(result[-1], control[-1])
                            for actual, expected in zip(result[:-2], control[:-2]):
                                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
                                self.assertTrue(np.isnan(actual[~expected_validity]).all())

    def test_host_nomask_all_masked_and_empty_coordinates(self):
        with Transformer.from_crs(4326, 32631) as transformer:
            for count in (0, 2):
                for mask in (np.ma.nomask, False, True):
                    with self.subTest(count=count, mask=mask):
                        x = np.ma.array(np.full(count, 3, dtype=np.int32), mask=mask)
                        y = np.full(count, 45, dtype=np.float32)
                        control = transformer.transform(
                            x.data, y, validity=np.full(count, not mask), return_status=True
                        )
                        actual = transformer.transform(x, y, return_status=True)
                        np.testing.assert_array_equal(actual[-1], control[-1])
                        for value, expected in zip(actual[:-1], control[:-1]):
                            np.testing.assert_allclose(value, expected, rtol=0, atol=1e-6)

    def assert_axis_result(self, transformer, always_xy):
        proj = runtime_proj()
        context = proj.proj_context_create()
        self.assertTrue(context)
        operation = None
        try:
            operation = proj.proj_create_crs_to_crs(
                context, b"EPSG:4326", b"EPSG:32631", None
            )
            self.assertTrue(operation)
            if always_xy:
                normalized = proj.proj_normalize_for_visualization(context, operation)
                self.assertTrue(normalized)
                proj.proj_destroy(operation)
                operation = normalized
            expected = proj.proj_trans(operation, 1, PJ_COORD((45.0, 3.0, 0.0, 0.0)))
            self.assertEqual(proj.proj_errno(operation), 0)
            x, y, status = transformer.transform([45.0], [3.0], return_status=True)
            np.testing.assert_allclose(
                [x[0], y[0]], list(expected.v)[:2], rtol=0, atol=1e-6
            )
            self.assertEqual(list(status), [RowStatus.OK])
        finally:
            if operation:
                proj.proj_destroy(operation)
            proj.proj_context_destroy(context)

    def test_record_preserves_axis_order_and_accepts_override(self):
        for always_xy in (False, True):
            with self.subTest(always_xy=always_xy):
                with Transformer.from_crs(4326, 32631, always_xy=always_xy) as original:
                    record = original.to_record()
                    self.assertIs(record["always_xy"], always_xy)
                    self.assert_axis_result(original, always_xy)
                for payload in (record, json.dumps(record)):
                    with Transformer.from_record(payload) as loaded:
                        self.assert_axis_result(loaded, always_xy)
                    with Transformer.from_record(payload, always_xy=not always_xy) as loaded:
                        self.assert_axis_result(loaded, not always_xy)
                self.assertIs(record["always_xy"], always_xy)

    def test_bare_resolution_record_axis_default_and_override(self):
        with Resolution.resolve(4326, 32631) as resolution:
            record = resolution.record()
        for always_xy in (None, False, True):
            with self.subTest(always_xy=always_xy):
                with Transformer.from_record(record, always_xy=always_xy) as loaded:
                    self.assert_axis_result(loaded, always_xy is not False)

    def test_record_rejects_non_boolean_axis_order(self):
        with Transformer.from_crs(4326, 32631) as transformer:
            record = transformer.to_record()
        for value in (None, 0, 1, "false", [], {}):
            for override in (None, False, True):
                with self.subTest(value=value, override=override):
                    invalid = {**record, "always_xy": value}
                    for payload in (invalid, json.dumps(invalid)):
                        with self.assertRaises(cugeo.proj.InvalidArgumentError):
                            Transformer.from_record(payload, always_xy=override)

    def test_record_rejects_duplicate_axis_order(self):
        with Resolution.resolve(4326, 32631) as resolution:
            text = json.dumps(resolution.record())
        for axes in (
            '"always_xy": false, "always_xy": true',
            '"always_xy": true, "always_xy": false',
            '"always_xy": true, "always_xy": true',
            '"always_xy": false, "always\\u005fxy": true',
        ):
            for override in (None, False, True):
                with self.subTest(axes=axes, override=override):
                    with self.assertRaises(cugeo.proj.InvalidArgumentError):
                        Transformer.from_record("{" + axes + "," + text[1:], always_xy=override)

    def test_record_preserves_native_json_parser_rejections(self):
        with Resolution.resolve(4326, 32631) as resolution:
            record = resolution.record()
        text = json.dumps(record)
        for payload in (
            "", "{not json", "[]", "[1]", "null", "1", '"record"', "true",
            "{\0" + text,
            '{"schema_version":999,' + text[1:],
            text[:-1] + ',"schema_version":999}',
            '{"schema_version":' + str(record["schema_version"]) + "," + text[1:],
            text.replace('"pinned": false', '"pinned": false, "pinned": true'),
            text.replace('"pinned": false', '"pinned": "yes"'),
        ):
            for loader in (Resolution.from_record, Transformer.from_record):
                with self.subTest(payload=payload, loader=loader.__qualname__):
                    with self.assertRaises(cugeo.proj.InvalidArgumentError):
                        loader(payload)

    def test_positional_native_record_keeps_bare_axis_semantics(self):
        with Resolution.resolve(4326, 32631) as resolution:
            payload = json.dumps(list(resolution.record().values()))
        with Resolution.from_record(payload):
            pass
        for override in (None, False, True):
            with self.subTest(override=override):
                with Transformer.from_record(payload, always_xy=override) as loaded:
                    self.assert_axis_result(loaded, override is not False)

    def test_record_axis_ignores_large_nested_and_quoted_values(self):
        with Resolution.resolve(4326, 32631) as resolution:
            text = json.dumps(resolution.record())
        ignored_values = {
            "large_integer": "1" * 5000,
            "deep_array": "[" * 200000 + "0" + "]" * 200000,
            "nested_axis": json.dumps({
                "preceding": 0,
                "always_xy": None,
                "quoted": '} , "always_xy": false, \\ [ { \0',
            }),
        }
        for name, ignored in ignored_values.items():
            for axis in (None, False, True):
                with self.subTest(ignored=name, axis=axis):
                    metadata = "" if axis is None else '"always\\u005fxy":' + json.dumps(axis) + ","
                    payload = (
                        ' \n{ "unused_before":' + ignored + "," + metadata
                        + text[1:-1] + ',"unused_after":' + ignored + "}"
                    )
                    with Resolution.from_record(payload):
                        pass
                    with Transformer.from_record(payload) as loaded:
                        self.assert_axis_result(loaded, axis is not False)

    def test_record_metadata_uses_the_native_nul_boundary(self):
        with Resolution.resolve(4326, 32631) as resolution:
            text = json.dumps(resolution.record())
        for axis in (None, False, True):
            prefix = text if axis is None else '{"always_xy":' + json.dumps(axis) + "," + text[1:]
            for suffix in ("junk", ',"always_xy":0', '{"always_xy":false,"always_xy":true}'):
                payload = prefix + "\0" + suffix
                with Resolution.from_record(payload):
                    pass
                for override in (None, False, True):
                    with self.subTest(axis=axis, suffix=suffix, override=override):
                        with Transformer.from_record(payload, always_xy=override) as loaded:
                            expected_axis = axis is not False if override is None else override
                            self.assert_axis_result(loaded, expected_axis)

    def test_geographic_to_geocentric_host_rows(self):
        with Transformer.from_crs("EPSG:4979", "EPSG:4978") as transformer:
            self.assertEqual(transformer.dimensions, 3)
            x, y, z, status, failures = transformer.transform(
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 90.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, math.nan],
                validity=[True, True, False, True],
                return_status=True,
                return_failures=True,
            )
        np.testing.assert_allclose(x[:2], [A, 0.0], atol=1e-6)
        np.testing.assert_allclose(z[:2], [0.0, B], atol=1e-6)
        self.assertEqual(
            list(status),
            [RowStatus.OK, RowStatus.OK, RowStatus.NULL_INPUT, RowStatus.INVALID_INPUT],
        )
        self.assertEqual(list(failures), [0, 0, RowFailure.NONE, RowFailure.INVALID_INPUT])
        self.assertTrue(np.isnan(x[2:]).all())

    def test_executor_and_axis_order_values_match_the_c_header(self):
        from cugeo.proj import transformer

        header = (
            pathlib.Path(__file__).resolve().parents[1] / "include/cugeo/proj/resolution.h"
        ).read_text()
        values = {name: int(value) for name, value in re.findall(r"(CUGEO_PROJ_\w+) = (\d+)", header)}
        self.assertEqual(values["CUGEO_PROJ_AXIS_ORDER_ALWAYS_XY"], transformer._ALWAYS_XY)
        self.assertEqual(values["CUGEO_PROJ_AXIS_ORDER_NATIVE"], transformer._NATIVE)
        self.assertEqual(values["CUGEO_PROJ_EXECUTOR_ROUTE"], transformer._ROUTE)

    def test_native_axis_order_takes_latitude_first(self):
        with Transformer.from_crs("EPSG:4979", "EPSG:4978") as xy_first, Transformer.from_crs(
            "EPSG:4979", "EPSG:4978", always_xy=False
        ) as native:
            xy = xy_first.transform([10.0], [45.0], [0.0])
            lat_first = native.transform([45.0], [10.0], [0.0])
        self.assertEqual(xy, lat_first)

    def test_the_dimension_of_the_pair_fixes_the_coordinates(self):
        with Transformer.from_crs("EPSG:4979", "EPSG:4978") as three:
            with self.assertRaisesRegex(ValueError, "supply z"):
                three.transform([0.0], [0.0])
        with Transformer.from_crs(4326, 32631) as two:
            self.assertEqual(two.dimensions, 2)
            with self.assertRaisesRegex(ValueError, "z is not accepted"):
                two.transform([3.0], [50.0], [0.0])

    def test_a_two_dimensional_pair_in_native_order_executes_as_a_route(self):
        with Transformer.from_crs(4326, 32631) as xy_first, Transformer.from_crs(
            4326, 32631, always_xy=False
        ) as native:
            self.assertEqual(native.dimensions, 2)
            x, y = xy_first.transform(np.array([3.5]), np.array([50.0]))
            easting, northing = native.transform(np.array([50.0]), np.array([3.5]))
        self.assertLessEqual(abs(easting[0] - x[0]), 1e-6)
        self.assertLessEqual(abs(northing[0] - y[0]), 1e-6)

    def test_projection_failures_follow_row_status(self):
        with Transformer.from_crs(4326, 32631) as transformer:
            _, _, status, failures = transformer.transform(
                [3.0, math.nan, 3.0],
                [50.0, 50.0, 50.0],
                validity=[True, True, False],
                return_status=True,
                return_failures=True,
            )
        self.assertEqual(
            list(status), [RowStatus.OK, RowStatus.INVALID_INPUT, RowStatus.NULL_INPUT]
        )
        self.assertEqual(
            list(failures), [RowFailure.NONE, RowFailure.INVALID_INPUT, RowFailure.NONE]
        )

    def test_record_round_trip_and_tamper_detection(self):
        with Transformer.from_crs("EPSG:4979", "EPSG:4978") as transformer:
            record = transformer.to_record()
            expected = transformer.transform([1.0], [2.0], [3.0])
        with Transformer.from_record(json.dumps(record)) as loaded:
            self.assertEqual(loaded.explain()["drift"], [])
            self.assertEqual(loaded.transform([1.0], [2.0], [3.0]), expected)
        record["operation"]["accuracy_metres"] = 123.0
        with self.assertRaises(cugeo.proj.UnsupportedError):
            Transformer.from_record(record)

    def test_a_projection_record_executes_the_same_plan(self):
        with Transformer.from_crs(4326, 32631) as transformer:
            record = transformer.to_record()
            expected = transformer.transform([3.0], [50.0])
        with Transformer.from_record(record) as loaded:
            self.assertEqual(loaded.transform([3.0], [50.0]), expected)

    def test_a_record_of_another_schema_version_is_refused(self):
        with Transformer.from_crs("EPSG:4979", "EPSG:4978") as transformer:
            record = transformer.to_record()
        self.assertEqual(record["schema_version"], 3)
        record["schema_version"] = 2
        with self.assertRaises(cugeo.proj.InvalidArgumentError):
            Transformer.from_record(record)

    def test_epoch_is_recorded_exactly(self):
        with Resolution.resolve(
            "EPSG:4979", "EPSG:4978", epoch=2006.0429245276637
        ) as resolution:
            epoch = resolution.explain()["resolution"]["epoch"]
        self.assertEqual(epoch, {"choice": "supplied", "decimal_year": "2006.0429245276637"})

    def test_authority_pin_and_actionable_rejection(self):
        with Resolution.resolve("EPSG:4267", "EPSG:4326", operation="EPSG:1173") as resolution:
            selected = resolution.explain()["resolution"]["selected"]
        self.assertEqual(selected["identifier"], "EPSG:1173")
        with self.assertRaisesRegex(cugeo.proj.MissingResourceError, "no resource directory"):
            Transformer.from_crs("EPSG:4326+5773", "EPSG:4979")

    def test_a_pin_no_executor_can_execute_is_rejected_with_both_reasons(self):
        with self.assertRaisesRegex(
            cugeo.proj.UnsupportedError,
            r"has no executor: projection plan: PROJ chooses an operation for each point of "
            r"EPSG:4267 to EPSG:4326.*; route: .*\(cart\) has no device form",
        ):
            Transformer.from_crs("EPSG:4267", "EPSG:4326", operation="EPSG:1173")


if __name__ == "__main__":
    unittest.main()
