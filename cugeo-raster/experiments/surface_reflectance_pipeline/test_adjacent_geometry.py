# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU controls for ordered complete-field selection and inventories.

Run with unittest discovery in this experiment. NumPy exercises the array
selection algorithm against a scalar first-complete model. These controls
establish no native interpolation, CUDA lifetime or real-scene qualification.
"""

import copy
import gc
import hashlib
import math
import tempfile
import unittest
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import geometry as native
import numpy as np
from adjacent_geometry import (
    compose_fields,
    compose_selected_fields,
    configurations,
    native_selection_invariant,
    take_complete,
)


class CompleteGeometryTests(unittest.TestCase):
    def compare_model(self, tiles):
        shape = tiles[0][0].shape
        expected = np.full((len(tiles[0]), *shape), np.nan, np.float32)
        expected_missing = np.ones(shape, bool)
        for position in np.ndindex(shape):
            for tile in tiles:
                row = [np.broadcast_to(field, shape)[position] for field in tile]
                if all(np.isfinite(value) for value in row):
                    expected[(slice(None), *position)] = row
                    expected_missing[position] = False
                    break
        output = np.full_like(expected, np.nan)
        missing = np.ones(shape, bool)
        for tile in tiles:
            take = take_complete(missing, tile, array_module=np)
            for destination, source in zip(output, tile, strict=True):
                np.copyto(destination, source, where=take)
        np.testing.assert_array_equal(missing, expected_missing)
        np.testing.assert_array_equal(output, expected)
        return output, missing

    def test_each_required_field_invalid_and_declared_precedence(self):
        shape = (5, 7)
        for invalid in (np.nan, np.inf, -np.inf):
            for field in range(7):
                with self.subTest(invalid=invalid, field=field):
                    tiles = [
                        [np.full(shape, 10 * tile + channel, np.float32) for channel in range(7)]
                        for tile in range(3)
                    ]
                    tiles[0][field][:, 2:] = invalid
                    tiles[1][(field + 1) % 7][:, 4:] = invalid
                    tiles[2][(field + 2) % 7][:, 6:] = invalid
                    self.compare_model(tiles)
                    self.compare_model([tiles[0], tiles[2], tiles[1]])

    def test_halo_and_band_dependent_validity(self):
        for shape in ((1, 1), (3, 5), (7, 9)):
            for band in range(13):
                with self.subTest(shape=shape, band=band):
                    y, x = np.indices(shape)
                    primary = [np.asarray(x + 10 * y + i, np.float32) for i in range(6)]
                    neighbor = [np.asarray(100 + x + 10 * y + i, np.float32) for i in range(6)]
                    primary[band % 6][(x + y + band) % 3 == 0] = np.nan
                    neighbor[(band + 1) % 6][(x + y + band) % 5 == 0] = np.nan
                    self.compare_model([primary + [band / 4], neighbor + [band / 3]])

    def test_wrap_values_are_copied_without_blending(self):
        primary = [np.array([[359, np.nan, 0, 360]], np.float32)]
        neighbor = [np.array([[1, 1, 359, 1]], np.float32)]
        output, missing = self.compare_model([primary, neighbor])
        np.testing.assert_array_equal(output, [[[359, 1, 0, 360]]])
        self.assertFalse(missing.any())

    def test_empty_required_fields_rejected(self):
        with self.assertRaises(ValueError):
            take_complete(np.ones((1, 1), bool), (), array_module=np)


class IlluminationSelectionTests(unittest.TestCase):
    def compare_model(self, candidates):
        shape = candidates[0].shape
        expected = np.full(shape, np.nan, np.float32)
        for position in np.ndindex(shape):
            expected[position] = next(
                (plane[position] for plane in candidates if math.isfinite(plane[position])),
                np.nan,
            )
        output = np.full(shape, np.nan, np.float32)
        missing = np.ones(shape, bool)
        for candidate in candidates:
            take = take_complete(missing, (candidate,), array_module=np)
            np.copyto(output, candidate, where=take)
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(missing, ~np.isfinite(expected))
        np.testing.assert_array_equal(
            np.signbit(output[output == 0]), np.signbit(expected[expected == 0])
        )
        return output

    def test_ordered_scalar_coverage_keeps_finite_zero_and_gaps(self):
        primary = np.array([[0, -0.0, np.nan, np.inf, -np.inf, np.nan]], np.float32)
        first = np.array([[0.25, 0.25, 0.25, np.nan, 0.25, np.nan]], np.float32)
        second = np.array([[0.5, 0.5, 0.5, 0.5, 0.5, np.nan]], np.float32)
        self.compare_model([primary, first, second])
        self.compare_model([primary, second, first])

    def test_analytic_illumination_with_different_product_coverage(self):
        for shape in ((1, 1), (5, 7), (7, 9)):
            y, x = np.indices(shape)
            candidates = []
            for product, factor in enumerate((1.03, 0.97, 1.01)):
                zenith = 20 + product + x + y
                illumination = (factor * np.cos(np.deg2rad(zenith))).astype(np.float32)
                illumination[(x + y + product) % 3 == 0] = np.nan
                illumination[(x + y) % 5 == 0] = np.nan
                candidates.append(illumination)
            self.compare_model(candidates)
            self.compare_model(list(reversed(candidates)))

    def test_polar_illumination_selection_needs_no_complete_geometry(self):
        """CPU selection policy; native polar sampling has a separate GPU oracle."""
        # docs/api-contract.md: calibration remains valid outside UTM convergence.
        illumination = np.full((1, 1), 1.03 * math.cos(math.radians(30)), np.float32)
        solar = [
            np.full((1, 1), 30, np.float32),
            np.full((1, 1), 120, np.float32),
            np.full((1, 1), np.nan, np.float32),
            np.full((1, 1), np.nan, np.float32),
            np.full((1, 1), np.nan, np.float32),
            illumination,
        ]
        _, _, selected = compose_fields([solar], [solar[1]], [1], array_module=np)
        np.testing.assert_array_equal(selected, -1)
        actual = self.compare_model([illumination, np.full((1, 1), 0.5, np.float32)])
        np.testing.assert_array_equal(actual, illumination)


class CompositionTests(unittest.TestCase):
    @staticmethod
    def tiles(shape, count):
        y, x = np.indices(shape)
        return [
            [np.asarray(10 * product + channel + x + 2 * y, np.float32) for channel in range(6)]
            for product in range(count)
        ]

    def compare_model(self, common, relatives, viewing, *, reference=None, reuse_buffer=False):
        shape = common[0][0].shape
        expected = np.full((7, *shape), np.nan, np.float32)
        expected_selection = np.full(shape, -1, np.int32)
        for position in np.ndindex(shape):
            for product in range(len(common)):
                row = [plane[position] for plane in common[product]]
                row[1] = relatives[product][position]
                row.append(np.broadcast_to(np.asarray(viewing[product], np.float32), shape)[position])
                if all(np.isfinite(value) for value in row):
                    expected[(slice(None), *position)] = row
                    expected_selection[position] = product
                    break

        def relative_fields():
            buffer = np.empty(shape, np.float32)
            for plane in relatives:
                if reuse_buffer:
                    np.copyto(buffer, plane)
                    yield buffer
                else:
                    yield plane

        result, actual_viewing, selected = compose_fields(
            common, relative_fields(), viewing, reference=reference, array_module=np
        )
        np.testing.assert_array_equal(selected, expected_selection)
        np.testing.assert_array_equal(np.stack((*result, actual_viewing)), expected)
        return result, selected

    def test_all_fields_and_declared_products_against_scalar_model(self):
        for count in (1, 2, 4):
            for shape in ((1, 1), (5, 7)):
                for channel in range(7):
                    for invalid in (np.nan, np.inf, -np.inf):
                        with self.subTest(
                            count=count, shape=shape, channel=channel, invalid=invalid
                        ):
                            common = self.tiles(shape, count)
                            viewing = list(range(count))
                            for product in range(count):
                                if channel == 6:
                                    viewing[product] = invalid
                                else:
                                    common[product][channel][:, product + 1 :] = invalid
                            self.compare_model(common, [tile[1] for tile in common], viewing)

    def test_matching_selection_shares_only_invariant_fields(self):
        common = self.tiles((5, 7), 3)
        common[0][0][:, 3:] = np.nan
        baseline = self.compare_model(common, [tile[1] for tile in common], [1, 2, 3])
        relatives = [tile[1] + np.float32(0.25) for tile in common]
        relatives[2].fill(np.nan)
        result, _ = self.compare_model(common, relatives, [4, 5, 6], reference=baseline)
        # compose_fields guarantees aliasing of invariant arrays for matching selections.
        for channel in (0, 2, 3, 4, 5):
            self.assertTrue(np.shares_memory(result[channel], baseline[0][channel]))
        self.assertFalse(np.shares_memory(result[1], baseline[0][1]))
        retained = np.stack(result).copy()
        del common, baseline
        gc.collect()
        np.testing.assert_array_equal(np.stack(result), retained)

    def test_changed_halo_product_uses_separate_invariants(self):
        common = self.tiles((5, 7), 2)
        baseline = self.compare_model(common, [tile[1] for tile in common], [1, 2])
        for position in ((0, 0), (0, 3), (4, 6), (2, 3)):
            with self.subTest(position=position):
                relatives = [tile[1].copy() for tile in common]
                relatives[0][position] = np.nan
                result, _ = self.compare_model(common, relatives, [3, 4], reference=baseline)
                for channel in (0, 2, 3, 4, 5):
                    self.assertFalse(np.shares_memory(result[channel], baseline[0][channel]))

    def test_band_dependent_viewing_missingness_and_remaining_gap(self):
        common = self.tiles((5, 7), 2)
        baseline = self.compare_model(common, [tile[1] for tile in common], [1, 2])
        self.compare_model(common, [tile[1] for tile in common], [np.nan, 2], reference=baseline)
        relatives = [tile[1].copy() for tile in common]
        for plane in relatives:
            plane[0, 0] = np.nan
        self.compare_model(common, relatives, [1, 2], reference=baseline)

    def test_band_can_recover_primary_relative_coverage(self):
        common = self.tiles((5, 7), 2)
        common[0][1].fill(np.nan)
        baseline = self.compare_model(common, [tile[1] for tile in common], [1, 2])
        relatives = [np.full((5, 7), 359, np.float32), np.full((5, 7), 1, np.float32)]
        self.compare_model(common, relatives, [3, 4], reference=baseline)

    def test_relative_iterator_can_reuse_temporary_storage(self):
        common = self.tiles((5, 7), 4)
        for product, tile in enumerate(common[:-1]):
            tile[0][:, product + 1 :] = np.nan
        self.compare_model(common, [tile[1] for tile in common], [1, 2, 3, 4], reuse_buffer=True)

    def test_nodal_viewing_coverage_changes_each_band_selection(self):
        shape = (5, 7)
        common = self.tiles(shape, 3)
        yy, xx = np.indices(shape)
        baseline = None
        for band in range(13):
            with self.subTest(band=band):
                viewing = [(p + band / 4 + xx / 2 + yy / 2).astype(np.float32) for p in range(3)]
                relatives = [tile[1].copy() for tile in common]
                for p in range(3):
                    viewing[p][(xx + yy + p + band) % 3 == 0] = np.nan
                    relatives[p][(xx + yy + p + band) % 5 == 0] = np.nan
                    viewing[p][0, 0] = np.nan
                result = self.compare_model(common, relatives, viewing, reference=baseline)
                if baseline is None:
                    baseline = result
                elif band == 1:
                    self.assertTrue(np.any(result[1] != baseline[1]))

    def test_empty_product_inventory_rejected(self):
        with self.assertRaises(ValueError):
            compose_fields([], [], [], array_module=np)


class ReferenceSelectionTests(unittest.TestCase):
    def test_serial_oracle_selects_whole_rows_and_preserves_uncovered_nan(self):
        from reference_geometry import first_complete

        candidates = np.array([
            [[[1, np.nan, 1, np.nan]], [[2, 2, np.nan, np.nan]]],
            [[[3, 3, 3, np.nan]], [[4, 4, 4, np.nan]]],
            [[[5, 5, 5, np.nan]], [[6, 6, 6, np.nan]]],
        ], np.float32)
        for order, value in (((0, 1, 2), 3), ((0, 2, 1), 5)):
            np.testing.assert_array_equal(first_complete(candidates[list(order)]),
                                          [[[1, value, value, np.nan]], [[2, value+1, value+1, np.nan]]])
        np.testing.assert_array_equal(first_complete(np.zeros((2, 1, 1, 1))), [[[0]]])

    def test_serial_oracle_rejects_missing_or_unknown_population(self):
        from reference_geometry import first_complete

        for shape in ((0, 7, 2, 3), (1, 0, 2, 3), (1, 7, 0, 3), (1, 7, 2, 0), (2, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                first_complete(np.empty(shape))


class NativeSelectionTests(unittest.TestCase):
    @staticmethod
    def relative(solar, mean):
        with np.errstate(invalid="ignore"):
            return (180 - np.abs((solar.astype(np.float64) - mean + 180) % 360 - 180)).astype(
                np.float32
            )

    @staticmethod
    def oracle(common, solar, means):
        expected = np.full((7, *solar[0].shape), np.nan, np.float32)
        selected = np.full(solar[0].shape, -1, np.int32)
        for position in np.ndindex(solar[0].shape):
            for product, (zenith, azimuth) in enumerate(means):
                sun = float(solar[product][position])
                delta = (sun - azimuth) % 360
                relative = 180 - min(delta, 360 - delta) if math.isfinite(delta) else np.nan
                row = [plane[position] for plane in common[product]]
                row[1] = np.float32(relative)
                row.append(np.float32(zenith))
                if all(math.isfinite(value) for value in row):
                    expected[(slice(None), *position)] = row
                    selected[position] = product
                    break
        return expected, selected

    def test_native_means_preserve_complete_selection_including_halo(self):
        # docs/api-contract.md: shared solar/elevation, scalar per-band viewing means.
        reference_means = [(0, 0), (90, 360), (1, 180)]
        for shape in ((1, 1), (5, 7)):
            for invalid_channel in range(6):
                common = CompositionTests.tiles(shape, 3)
                y, x = np.indices(shape)
                solar = [
                    ((359 + x * 3 + y * 31 + p * 89) % 360).astype(np.float32) for p in range(3)
                ]
                for p in range(2):
                    for position in (
                        (0, 0),
                        (p * (shape[0] - 1), shape[1] - 1),
                        (shape[0] - 1, p * (shape[1] - 1)),
                    ):
                        if invalid_channel == 1:
                            solar[p][position] = np.nan
                            common[p][2][position] = np.nan
                        else:
                            common[p][invalid_channel][position] = (np.nan, np.inf)[p]
                for tile, sun, (_, azimuth) in zip(common, solar, reference_means, strict=True):
                    tile[1] = self.relative(sun, azimuth)
                baseline, _, selection = compose_fields(
                    common,
                    [tile[1] for tile in common],
                    [z for z, _ in reference_means],
                    array_module=np,
                )
                _, expected_selection = self.oracle(common, solar, reference_means)
                np.testing.assert_array_equal(selection, expected_selection)
                for means in ([(90, 360), (0, 0), (45, 359)], [(5, 1), (2, 180), (0, 0)]):
                    self.assertTrue(native_selection_invariant(reference_means, means))
                    buffer = np.empty(shape, np.float32)

                    def relatives(solar=solar, means=means, buffer=buffer):
                        for sun, (_, azimuth) in zip(solar, means, strict=True):
                            np.copyto(buffer, self.relative(sun, azimuth))
                            yield buffer

                    result, viewing = compose_selected_fields(
                        baseline, selection, relatives(), [z for z, _ in means], array_module=np
                    )
                    expected, expected_selection = self.oracle(common, solar, means)
                    np.testing.assert_array_equal(selection, expected_selection)
                    np.testing.assert_array_equal(np.stack((*result, viewing)), expected)
                    for channel in (0, 2, 3, 4, 5):
                        self.assertTrue(np.shares_memory(result[channel], baseline[channel]))
                    self.assertFalse(np.shares_memory(result[1], buffer))

    def test_unproven_reference_or_band_means_decline_reuse(self):
        valid = [(0, 0), (90, 360), (45, 180)]
        for product in range(3):
            for channel, outside in ((0, (-1, 91)), (1, (-1, 361))):
                for value in (*outside, np.nan, np.inf, -np.inf, 1e100):
                    changed = [list(pair) for pair in valid]
                    changed[product][channel] = value
                    self.assertFalse(native_selection_invariant(valid, changed))
                    self.assertFalse(native_selection_invariant(changed, valid))
                    self.assertFalse(native_selection_invariant(changed, changed))
        self.assertFalse(native_selection_invariant([], []))
        self.assertFalse(native_selection_invariant(valid, valid[:-1]))

    def test_missing_reference_viewing_and_changed_band_validity_use_complete_selection(self):
        common = CompositionTests.tiles((5, 7), 2)
        solar = [np.full((5, 7), value, np.float32) for value in (359, 1)]
        for reference_means, means in (
            ([(np.nan, 0), (2, 360)], [(1, 180), (3, 0)]),
            ([(1, 0), (2, 360)], [(np.nan, 180), (3, 0)]),
            ([(1, np.nan), (2, 360)], [(1, 180), (3, 0)]),
            ([(1, 0), (2, 360)], [(1, np.nan), (3, 0)]),
        ):
            self.assertFalse(native_selection_invariant(reference_means, means))
            relative = [
                self.relative(sun, a) for sun, (_, a) in zip(solar, reference_means, strict=True)
            ]
            reference, _, selected = compose_fields(
                common, relative, [z for z, _ in reference_means], array_module=np
            )
            relative = [self.relative(sun, a) for sun, (_, a) in zip(solar, means, strict=True)]
            relative[1][0, 0] = np.nan
            solar_with_gap = [sun.copy() for sun in solar]
            solar_with_gap[1][0, 0] = np.nan
            result, viewing, selected = compose_fields(
                common,
                relative,
                [z for z, _ in means],
                array_module=np,
                reference=(reference, selected),
            )
            expected, expected_selection = self.oracle(common, solar_with_gap, means)
            np.testing.assert_array_equal(selected, expected_selection)
            np.testing.assert_array_equal(np.stack((*result, viewing)), expected)

    def test_selected_outputs_retain_arrays_after_inputs_released(self):
        common = CompositionTests.tiles((5, 7), 2)
        common[0][0][:, 3:] = np.nan
        reference, _, selection = compose_fields(
            common, [tile[1] for tile in common], [1, 2], array_module=np
        )
        result, viewing = compose_selected_fields(
            reference,
            selection,
            [tile[1] for tile in common],
            [1, 2],
            array_module=np,
        )
        expected = np.stack((*result, viewing)).copy()
        del common, reference, selection
        gc.collect()
        np.testing.assert_array_equal(np.stack((*result, viewing)), expected)


class NativeCompositionTests(unittest.TestCase):
    """CPU composition with supplied fields at the native CUDA sampling boundary."""

    def setUp(self):
        self.enterContext(patch.object(native, "cp", np))

    @staticmethod
    def owner(common, solar, means):
        owner = native.NativeGeometry.__new__(native.NativeGeometry)
        owner._nodal = False
        owner.stream = nullcontext()
        owner.halo_shape = solar[0].shape
        owner.shape = tuple(size - 2 for size in owner.halo_shape)
        owner._halos, owner._bands, owner._viewing = {}, {}, {}
        tiles = []
        for product, planes in enumerate(common):

            def relative_azimuth(*, out, band, product=product, **kwargs):
                np.copyto(
                    out, NativeSelectionTests.relative(solar[product], means[band][product][1])
                )

            tiles.append(
                SimpleNamespace(
                    halo=native.SurfaceGeometryFields(*planes),
                    plan=SimpleNamespace(
                        viewing_zenith=[means[b][product][0] for b in native.BANDS],
                        viewing_azimuth=[means[b][product][1] for b in native.BANDS],
                    ),
                    prepared=SimpleNamespace(relative_azimuth=relative_azimuth),
                    scratch=None,
                )
            )
        owner._primary_halo = owner.halo = tiles[0].halo
        owner.plan, owner.prepared, owner.scratch = tiles[0].plan, tiles[0].prepared, None
        owner._neighbors = tiles[1:]
        return owner

    def test_uncovered_corners_holes_and_complete_overlap_selection_across_bands(self):
        # docs/api-contract.md: invalid geometry samples propagate as NaN.
        shape = (5, 7)
        reference_means = [(1, 0), (2, 360), (3, 180)]
        means = {band: reference_means for band in native.BANDS}
        means["B8A"] = [(4, 180), (5, 1), (6, 359)]
        means["B12"] = [(np.nan, 0), (7, 90), (8, 270)]
        means["B02"] = [(np.nan, 0)] * 3
        for invalid_channel in range(6):
            for order in ((0, 1, 2), (0, 2, 1)):
                with self.subTest(invalid_channel=invalid_channel, order=order):
                    common = CompositionTests.tiles(shape, 3)
                    solar = [np.full(shape, sun, np.float32) for sun in (359, 1, 180)]

                    def invalidate(product, channel, position, common=common, solar=solar):
                        common[product][channel][position] = np.nan
                        if channel == 1:
                            solar[product][position] = np.nan
                            common[product][2][position] = np.nan

                    for product in range(3):
                        for position in ((0, 0), (0, 6), (4, 0), (4, 6), (2, 3)):
                            invalidate(product, (invalid_channel + product) % 6, position)
                    invalidate(0, invalid_channel, (1, 2))
                    invalidate(0, invalid_channel, (1, 3))
                    invalidate(1, (invalid_channel + 1) % 6, (1, 3))
                    for product in range(3):
                        common[product][1] = NativeSelectionTests.relative(
                            solar[product], reference_means[product][1]
                        )
                    common, solar = [common[p] for p in order], [solar[p] for p in order]
                    ordered_means = {b: [values[p] for p in order] for b, values in means.items()}
                    owner = self.owner(common, solar, ordered_means)
                    for band in ("B04", "B8A", "B12", "B02", "B8A"):
                        expected, selected = NativeSelectionTests.oracle(
                            common, solar, ordered_means[band]
                        )
                        halo = owner._halo_for_band(band)
                        if band == "B04":
                            owner.halo = halo
                            np.testing.assert_array_equal(owner._selection, selected)
                        np.testing.assert_array_equal(np.stack(halo._arrays()), expected[:6])
                        np.testing.assert_array_equal(
                            np.stack(owner.for_band(band)._arrays()), expected[:6, 1:-1, 1:-1]
                        )
                        coordinates = owner.coordinates(band)
                        for name, channel in (
                            ("solar_zenith_deg", 0),
                            ("relative_azimuth_deg", 1),
                            ("view_zenith_deg", 6),
                            ("elevation_km", 4),
                        ):
                            np.testing.assert_array_equal(
                                coordinates[name], expected[channel, 1:-1, 1:-1]
                            )


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.products = [self.root / name for name in ("primary.SAFE", "a.SAFE", "b.SAFE")]
        self.terrain = str(self.root / "N42W071.hgt")
        self.resources = {self.terrain: "terrain"}
        for i, product in enumerate(self.products):
            for name in ("MTD_MSIL1C.xml", "GRANULE/G/MTD_TL.xml"):
                self.resources[str(product / name)] = str(i)
        self.configuration = {
            "l1c": str(self.products[0]),
            "l1c_neighbors": [str(p) for p in self.products[1:]],
            "geometry": {"resource_sha256": self.resources, "hgt_cells": [[-71, 42]]},
        }

    def test_products_keep_own_identities_and_shared_terrain(self):
        original = copy.deepcopy(self.configuration)
        result = configurations(self.configuration)
        self.assertEqual([c["l1c"] for c in result], [str(p) for p in self.products])
        for c, product in zip(result, self.products, strict=True):
            self.assertNotIn("l1c_neighbors", c)
            self.assertEqual(
                c["geometry"]["resource_sha256"],
                {
                    path: digest
                    for path, digest in self.resources.items()
                    if path == self.terrain or Path(path).is_relative_to(product)
                },
            )
        self.assertEqual(self.configuration, original)

    def test_extra_declarations_remain_for_native_inventory_rejection(self):
        extra = str(self.root / "undeclared.SAFE/MTD_MSIL1C.xml")
        self.resources[extra] = "extra"
        for child in configurations(self.configuration):
            self.assertIn(extra, child["geometry"]["resource_sha256"])

    def test_single_product_inventory_unchanged(self):
        self.configuration.pop("l1c_neighbors")
        (result,) = configurations(self.configuration)
        self.assertEqual(result, self.configuration)

    def test_neighbor_declaration_requires_ordered_paths(self):
        for neighbors in (None, "a.SAFE", {"a.SAFE"}, [None], [1]):
            with self.subTest(neighbors=neighbors):
                self.configuration["l1c_neighbors"] = neighbors
                with self.assertRaises(TypeError):
                    configurations(self.configuration)


class GeometryCloseTests(unittest.TestCase):
    """CPU resource-protocol model; no CUDA completion or native-owner proof."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "dem"
        path.write_bytes(b"geometry lifetime control")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        self.configuration = {
            "l1c": "primary",
            "paths": {"dem": str(path)},
            "hashes": {"dem": digest},
            "geometry": {"resource_sha256": {str(path): digest}},
        }

    class Refusal(Exception):
        pass

    class Stream:
        pending = True
        failure = None

        def synchronize(self):
            if self.failure is not None:
                raise self.failure
            self.pending = False

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class Resource:
        def __init__(self, stream):
            self.stream, self.closed, self.blocked = stream, False, False
            self.error = GeometryCloseTests.Refusal()

        def close(self):
            if self.stream.pending or self.closed:
                raise AssertionError("Close preceded drain or revisited a closed provider")
            if self.blocked:
                raise self.error
            self.closed = True

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    def initialize(self, tile, configuration, source_window_shape):
        tile.plan = tile._own(self.Resource(tile.stream))
        tile.prepared = tile._own(self.Resource(tile.stream))
        tile.halo, tile._nodal = None, False

    def make(self, cls=native._TileGeometry, stream=None):
        stream = stream or self.Stream()
        c = copy.deepcopy(self.configuration)
        def initialize(tile, configuration, source_window_shape):
            self.initialize(tile, configuration, source_window_shape)

        with patch.object(native._TileGeometry, "_initialize", initialize):
            return cls(c, stream=stream)

    @staticmethod
    def captured(action):
        try:
            action()
        except BaseException as error:
            return error
        raise AssertionError("Expected failure did not occur")

    def test_failed_close_retries_owner_and_preserves_dependencies(self):
        for cls in (native._TileGeometry, native.NativeGeometry):
            for failure in ("plan", "prepared", "neighbor", "sampler"):
                with self.subTest(cls=cls.__name__, failure=failure):
                    geometry = self.make(cls)
                    neighbor = geometry._own(self.make(stream=geometry.stream))
                    sampler = geometry._field_sampler = geometry._own(self.Resource(geometry.stream))
                    target = {"plan": geometry.plan, "prepared": geometry.prepared,
                              "neighbor": neighbor.prepared, "sampler": sampler}[failure]
                    target.blocked = True
                    self.assertIs(self.captured(geometry.close), target.error)
                    self.assertFalse(geometry._closed)
                    self.assertFalse(geometry.plan.closed, "Dependency closed after provider refusal")
                    if failure != "plan":
                        self.assertFalse(geometry.prepared.closed)
                    if failure in ("neighbor", "sampler"):
                        self.assertFalse(neighbor.plan.closed)
                    target.blocked = False
                    geometry.close()
                    geometry.close()
                    self.assertTrue(geometry._closed)
                    self.assertTrue(all(r.closed for r in (geometry.plan, geometry.prepared,
                                                          neighbor.plan, neighbor.prepared, sampler)))

    def test_stream_drain_failure_retains_every_owner(self):
        geometry = self.make()
        failure = self.Refusal()
        geometry.stream.failure = failure
        self.assertIs(self.captured(geometry.close), failure)
        self.assertFalse(geometry._closed)
        self.assertFalse(geometry.plan.closed or geometry.prepared.closed)
        geometry.stream.failure = None
        geometry.close()
        self.assertTrue(geometry.plan.closed and geometry.prepared.closed)

    def test_body_error_survives_failed_cleanup_and_allows_retry(self):
        geometry = self.make(native.NativeGeometry)
        primary = ValueError()
        geometry.prepared.blocked = True

        def body():
            with geometry:
                raise primary

        self.assertIs(self.captured(body), primary)
        self.assertIs(primary.cleanup_error, geometry.prepared.error)
        self.assertFalse(geometry.plan.closed)
        geometry.prepared.blocked = False
        geometry.close()
        self.assertTrue(geometry.plan.closed and geometry.prepared.closed)

    def test_constructor_error_survives_cleanup_refusal(self):
        for cls in (native._TileGeometry, native.NativeGeometry):
            with self.subTest(cls=cls.__name__):
                primary = ValueError()
                geometry = cls.__new__(cls)

                def initialize(tile, configuration, source_window_shape):
                    self.initialize(tile, configuration, source_window_shape)
                    if cls is native._TileGeometry:
                        tile.prepared.blocked = True
                        raise primary

                def halo(owner, band):
                    owner._neighbors[-1].prepared.blocked = True
                    raise primary

                c = dict(self.configuration, l1c_neighbors=["neighbor"])
                with patch.object(native._TileGeometry, "_initialize", initialize), \
                     patch.object(native.NativeGeometry, "_halo_for_band", halo):
                    self.assertIs(self.captured(lambda: cls.__init__(geometry, c, stream=self.Stream())), primary)
                target = (geometry if cls is native._TileGeometry else geometry._neighbors[-1])
                self.assertIs(primary.cleanup_error, target.prepared.error)
                self.assertFalse(target.plan.closed or geometry.plan.closed)
                target.prepared.blocked = False
                geometry.close()
                self.assertTrue(target.prepared.closed and target.plan.closed
                                and geometry.prepared.closed and geometry.plan.closed)


class MetadataTests(unittest.TestCase):
    def test_separate_native_plans_consume_own_metadata_and_shared_dem(self):
        from affine import Affine
        from cugeo.raster.io.sentinel2 import Sentinel2Product
        from cugeo.raster.extensions.sentinel2.surface_reflectance import SurfaceGeometryPlan
        from python_tests.surface_geometry_fixtures import safe_geometry

        with tempfile.TemporaryDirectory() as directory:
            dem = Path(directory) / "N42W071.hgt"
            np.full((1201, 1201), 100, dtype=">i2").tofile(dem)
            products, resources = [], [dem]
            for index in range(3):
                location = Path(directory) / str(index)
                location.mkdir()
                safe, _, _ = safe_geometry(location)
                tile = safe / "GRANULE/G/MTD_TL.xml"
                tree = ET.parse(tile)
                for element in tree.iter():
                    name = element.tag.rsplit("}", 1)[-1]
                    if name == "ULX":
                        element.text = str(300000 + index * 70)
                    if name in ("COL_STEP", "ROW_STEP"):
                        element.text = str(40 + index * 10)
                    if name == "Mean_Viewing_Incidence_Angle":
                        band = int(element.attrib["bandId"])
                        element.find("ZENITH_ANGLE").text = str(index + band / 8)
                        element.find("AZIMUTH_ANGLE").text = str(100 + index + band)
                tree.write(tile)
                products.append(str(safe))
                resources.extend((safe / "MTD_MSIL1C.xml", tile))
            configuration = {
                "l1c": products[0],
                "l1c_neighbors": products[1:],
                "geometry": {
                    "resource_sha256": {
                        str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in resources
                    },
                },
            }
            for index, child in enumerate(configurations(configuration)):
                with (
                    Sentinel2Product(child["l1c"]) as product,
                    SurfaceGeometryPlan(
                        product,
                        shape=(5, 7),
                        transform=Affine.from_gdal(300045, 10, 0, 4700035, 0, -10),
                        epsg=32619,
                        dem=directory,
                        hgt_cells=[(-71, 42)],
                    ) as plan,
                ):
                    self.assertEqual(set(plan.resources), set(child["geometry"]["resource_sha256"]))
                    np.testing.assert_array_equal(plan.viewing_zenith, index + np.arange(13) / 8)
                    np.testing.assert_array_equal(plan.viewing_azimuth, 100 + index + np.arange(13))
                    self.assertEqual(plan.irradiance_factor, 1.03)


if __name__ == "__main__":
    unittest.main()
