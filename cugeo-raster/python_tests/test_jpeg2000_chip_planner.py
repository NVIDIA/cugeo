# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import types
import unittest

import numpy as np

import cugeo.raster
from cugeo.raster.io import _chips


def codec_info(width, height, tile_width, tile_height):
    return types.SimpleNamespace(
        width=width,
        height=height,
        components=1,
        tile_width=tile_width,
        tile_height=tile_height,
        tiles_x=(width + tile_width - 1) // tile_width,
        tiles_y=(height + tile_height - 1) // tile_height,
        tile_x_origin=0,
        tile_y_origin=0,
    )


class Jpeg2000ChipPlannerTests(unittest.TestCase):
    def assert_unique_coverage(self, batches, width, height, chip_shape):
        self.assertTrue(batches)
        covered = np.zeros((height, width), dtype=bool)
        seen = set()
        for batch in batches:
            self.assertTrue(batch)
            for window in batch:
                x, y, chip_width, chip_height = window.flatten()
                self.assertNotIn((x, y, chip_width, chip_height), seen)
                seen.add((x, y, chip_width, chip_height))
                self.assertEqual((chip_height, chip_width), chip_shape)
                self.assertGreaterEqual(x, 0)
                self.assertGreaterEqual(y, 0)
                self.assertLessEqual(x + chip_width, width)
                self.assertLessEqual(y + chip_height, height)
                covered[y:y + chip_height, x:x + chip_width] = True
        self.assertTrue(covered.all())

    def test_small_tiles_emit_each_square_chip_once_in_first_occurrence_order(self):
        info = codec_info(8, 8, 2, 2)
        expected = tuple(
            (x, y, 4, 4) for y in (0, 2, 4) for x in (0, 2, 4)
        )
        batches = _chips._jpeg2000_chip_batches(info, (4, 4), 2)
        windows = tuple(window.flatten() for batch in batches for window in batch)
        self.assertEqual(windows, expected)
        self.assertEqual(
            batches,
            _chips._jpeg2000_chip_batches(info, (4, 4), 2),
        )
        self.assert_unique_coverage(batches, 8, 8, (4, 4))

    def test_rectangular_chips_and_partial_edge_tiles_cover_source(self):
        for width, height, tile_width, tile_height, shape in (
            (11, 9, 3, 2, (4, 5)),
            (13, 10, 4, 3, (4, 6)),
        ):
            with self.subTest(size=(width, height), shape=shape):
                info = codec_info(width, height, tile_width, tile_height)
                batches = _chips._jpeg2000_chip_batches(info, shape, 3)
                self.assert_unique_coverage(batches, width, height, shape)

    def test_tiff_sibling_windows_cover_source_once(self):
        info = types.SimpleNamespace(
            width=8, height=8, tiled=True, block_width=2, block_height=2
        )
        waves = _chips._tiff_chip_waves(info, (4, 4), 16)
        self.assert_unique_coverage(waves, 8, 8, (4, 4))


if __name__ == "__main__":
    unittest.main()
