# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for the boundary oracle and comparison failure modes."""

import copy
import hashlib
import unittest

import numpy as np
from check_adjacent_boundary import (
    FIELDS, MODES, OUTPUTS, check_baseline, check_baseline_arrays, check_registration, compare_array,
    compare_outputs, regions, select_complete,
)


class BoundaryOracleTests(unittest.TestCase):
    def test_each_field_controls_whole_tuple_and_declared_precedence(self):
        for channel in range(len(FIELDS)):
            for invalid in (np.nan, np.inf, -np.inf):
                candidates = np.array([[np.full((1, 4), p*10+k, np.float32)
                                        for k in range(7)] for p in range(3)])
                candidates[0, channel, :, 1:] = invalid
                candidates[1, (channel+1) % 7, :, 2:] = invalid
                candidates[2, channel, :, 3] = invalid
                for order, winners in (((0, 1, 2), (0, 1, 2, -1)), ((0, 2, 1), (0, 1, 1, -1))):
                    with self.subTest(channel=channel, invalid=invalid, order=order):
                        values, selected = select_complete(candidates[list(order)])
                        self.assertEqual(values.dtype, np.dtype(np.float32))
                        self.assertEqual(selected.dtype, np.dtype(np.int32))
                        np.testing.assert_array_equal(selected, [winners])
                        for col, winner in enumerate(winners):
                            if winner < 0:
                                self.assertTrue(np.isnan(values[:, 0, col]).all())
                            else:
                                np.testing.assert_array_equal(values[:, 0, col],
                                                              np.arange(7) + 10*order[winner])

    def test_unknown_or_empty_candidate_population_fails(self):
        for data in (np.empty((0, 7, 2, 3), np.float32), np.empty((2, 6, 2, 3), np.float32),
                     np.empty((1, 7, 0, 3), np.float32), np.ones((1, 7, 2, 3), np.float64)):
            with self.subTest(shape=data.shape), self.assertRaises(ValueError):
                select_complete(data)

    @staticmethod
    def fixture(shape=(4, 4)):
        d = {"height": shape[0], "width": shape[1], "transform": [0, 10, 0, 20, 0, -10], "crs": "EPSG:32619"}
        arrays = {}
        for mode in MODES:
            for name in OUTPUTS:
                dtype = {"status": np.uint8, "validity": np.uint8, "encoded": np.uint16,
                         "solar_vectors": np.float64}.get(name, np.float32)
                size = {"validity": ((np.prod(shape)+7)//8,), "source_toa": (6, 8),
                        "solar_vectors": (2, 3)}.get(name, shape)
                arrays[f"{mode}/{name}"] = np.full(size, 1, dtype)
            arrays[f"{mode}/status"].fill(0)
            arrays[f"{mode}/validity"] = np.packbits(np.ones(np.prod(shape), np.uint8), bitorder="little")
        return arrays, d

    def test_boundary_regions_cover_both_sides_and_fail_outside(self):
        _, d = self.fixture()
        sides, seam = regions(d, "y", 0)
        np.testing.assert_array_equal(np.stack(sides)[:, :, 0],
                                      [[False, False, True, True], [True, True, False, False]])
        np.testing.assert_array_equal(seam[:, 0], [False, True, True, False])
        for axis, position in (("y", 1000), ("x", -20), ("y", np.nan)):
            with self.subTest(axis=axis), self.assertRaises(ValueError):
                regions(d, axis, position)

    def test_wrong_values_masks_encoded_and_missing_seam_fail(self):
        expected, d = self.fixture()
        compare_outputs(expected, expected, d, "y", 0)
        for key, at, value in (("nearest/surface", (1, 1), 1.001),
                               ("nearest/surface", (0, 0), 1.001),
                               ("bilinear/status", (1, 1), 1),
                               ("bilinear/validity", (0,), 0),
                               ("nearest/encoded", (2, 2), 2),
                               ("nearest/relative_azimuth", (2, 2), 1.5)):
            actual = {k: v.copy() for k, v in expected.items()}
            actual[key][at] = value
            with self.subTest(key=key, at=at), self.assertRaises(AssertionError):
                compare_outputs(actual, expected, d, "y", 0)
        for change in ("unknown", "all_nan", "no_seam", "wrong_dtype", "cropped"):
            actual = {k: v.copy() for k, v in expected.items()}
            if change == "unknown":
                actual["unknown/field"] = np.ones((2, 2))
            elif change == "all_nan":
                actual["nearest/surface"].fill(np.nan)
            elif change == "no_seam":
                actual["nearest/surface"][1:3] = np.nan
            elif change == "wrong_dtype":
                actual["nearest/encoded"] = actual["nearest/encoded"].astype(np.uint8)
            else:
                actual["nearest/surface"] = actual["nearest/surface"][:2]
            with self.subTest(change=change), self.assertRaises(AssertionError):
                compare_outputs(actual, actual, d, "y", 0)

    def test_matching_paths_cannot_share_inconsistent_final_validity(self):
        for mode in MODES:
            for value in (np.nan, np.inf, -np.inf):
                outputs, destination = self.fixture()
                outputs[f"{mode}/surface"][1, 1] = value
                outputs[f"{mode}/encoded"][1, 1] = 0
                with self.subTest(mode=mode, value=value), self.assertRaises(AssertionError):
                    compare_outputs(outputs, outputs, destination, "y", 0)
            outputs, destination = self.fixture()
            outputs[f"{mode}/status"][1, 1] = 2
            flags = np.ones((4, 4), np.uint8)
            flags[1, 1] = 0
            outputs[f"{mode}/validity"] = np.packbits(flags, bitorder="little")
            with self.subTest(mode=mode, finite_but_invalid=True), self.assertRaises(AssertionError):
                compare_outputs(outputs, outputs, destination, "y", 0)
            for surface, encoded in ((np.inf, 0), (np.nan, 1)):
                outputs[f"{mode}/surface"][1, 1] = surface
                outputs[f"{mode}/encoded"][1, 1] = encoded
                with self.subTest(mode=mode, surface=surface, encoded=encoded), self.assertRaises(AssertionError):
                    compare_outputs(outputs, outputs, destination, "y", 0)

    def test_bitmap_payload_exact_padding_unspecified(self):
        actual, _ = self.fixture((3, 3))
        packed = actual["nearest/validity"]
        padding = packed.copy()
        padding[-1] ^= np.uint8(128)
        compare_array(padding, packed, "validity", (3, 3))
        padding[0] ^= np.uint8(1)
        with self.assertRaises(AssertionError):
            compare_array(padding, packed, "validity", (3, 3))

    def test_archived_baseline_is_bound_to_recorded_payloads(self):
        arrays = {"nearest/surface": np.array([[.1, .2]], np.float32)}
        value = arrays["nearest/surface"]
        report = {"checks": {"nearest/surface": {"elements": 2, "dtype": "float32",
                   "sha256": hashlib.sha256(value.tobytes()).hexdigest()}}}
        check_baseline_arrays(report, arrays)
        for changed in ({}, {"unknown": value}, {"nearest/surface": value + .01}):
            with self.assertRaises(ValueError):
                check_baseline_arrays(report, changed)

    def test_registration_and_baseline_context_cannot_change(self):
        _, d = self.fixture()
        c = {"destination": d, "l1c": "primary", "l1c_neighbors": ["neighbor"], "geometry": {}}
        receipt = {"registration": {"offset": [.5, .5], "step": [64, 64], "convention": "pixel_corner"},
                   "grid_shape": [3, 4]}
        check_registration(receipt, receipt)
        for field in ("registration", "grid_shape"):
            wrong = dict(receipt, **{field: None})
            with self.subTest(field=field), self.assertRaises(AssertionError):
                check_registration(wrong, receipt)
        report = {"passed": True, "source_head": "a"*40, "global_correction_context_preserved": True,
                  "native_owners_closed_before_comparison": True, "destination": d,
                  "correction": "terrain", "ordering": "ortho-first", "grid_step": 64,
                  "candidate_primary": "primary", "candidate_neighbor": ["neighbor"]}
        check_baseline(report, c, c, 64)
        for key, value in (("source_head", "unknown"), ("destination", d | {"height": 2}),
                           ("candidate_neighbor", ["other"]), ("global_correction_context_preserved", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_baseline(report | {key: value}, c, c, 64)
        wrong = copy.deepcopy(c)
        wrong["source_shape"] = [1, 1]
        with self.assertRaises(ValueError):
            check_baseline(report, wrong, c, 64)


if __name__ == "__main__":
    unittest.main()
