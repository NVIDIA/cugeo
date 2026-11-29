# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""On-demand CPU private-DSO ownership controls; no CUDA initialization."""

import os

import pytest
from cugeo.raster.errors import CugeoRasterError
from surface_resources import OrthometricDem

pytestmark = pytest.mark.skipif(
    os.environ.get("CUGEO_TEST_PRIVATE_SURFACE_LIBRARY") != "1",
    reason="requires private CUGEO_RASTER_LIBRARY and CPU control opt-in",
)


def test_orthometric_handle_lifetime(tmp_path):
    n = 1201
    (tmp_path / "N00E000.hgt").write_bytes(b"\x00\x07" * (n * n))
    with OrthometricDem(tmp_path, hgt_cells=[(0, 0)]) as dem:
        assert dem.nbytes >= n * n * 8
    dem.close()
    with pytest.raises(ValueError):
        _ = dem.nbytes


def test_invalid_cells_before_missing_directory(tmp_path):
    with pytest.raises(CugeoRasterError) as failure:
        OrthometricDem(tmp_path / "absent", hgt_cells=[(180, 0)])
    assert failure.value.code == 1
