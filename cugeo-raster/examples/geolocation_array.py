# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reproject a registered array on the current CuPy stream."""

import json
import numpy as np
import cupy as cp
from cugeo.raster.geolocation import GeolocationGrid
from cugeo.raster.warp import reproject
from cugeo.raster.enums import Resampling

rows, columns = np.indices((7, 13), dtype=np.float64)
x = 500000 + 20 * columns
y = 70 - 10 * rows
source = cp.asarray((5 + 17 * rows + 3 * columns).astype(np.float32)[None])
with GeolocationGrid(x, y, source_shape=(7, 13), crs="EPSG:32631") as grid:
    result = reproject(source, src_geoloc_array=grid, dst_crs="EPSG:32631",
                       resampling=Resampling.bilinear, return_receipt=True)
    assert result.data.shape == (1, 4, 14)
    print(json.dumps({"shape": list(result.data.shape),
                      "transform": list(result.transform.to_gdal()),
                      "planning": result.receipt.geometry_planning}))
