# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand ordered public JP2 partition pairs through one shared pool."""

import os
import unittest

from python_tests.test_jpeg2000_public_masks_cuda import partitioned_pairs


@unittest.skipUnless(os.environ.get("CUGEO_RASTER_RUN_JP2_MASKS_CUDA") == "1", "on-demand JP2 CUDA suite")
class Jpeg2000PublicMaskPartitionPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        global cp
        import cupy as cp
        cp.empty(1)

    def test_public_partitioned_pixels_masks_fill_rank_strides_and_pool_pressure(self):
        partitioned_pairs(self, cp)

    def test_public_partitioned_native_pairs(self):
        partitioned_pairs(self, cp, grid=(0, False))

    def test_public_partitioned_reduced_pairs(self):
        partitioned_pairs(self, cp, grid=(1, False))

    def test_public_partitioned_affine_pairs(self):
        partitioned_pairs(self, cp, grid=(0, True))

    def test_public_partitioned_grid_transition_reuse(self):
        partitioned_pairs(self, cp, transitions=True)
