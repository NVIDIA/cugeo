# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import cupy as cp
import numpy as np
import pyproj

from cugeo.proj import RowStatus, Transformer

longitude = np.asarray([3.0, 6.0], dtype=np.float64)
latitude = np.asarray([0.0, 45.0], dtype=np.float64)
reference = pyproj.Transformer.from_crs(4326, 32631, always_xy=True)
expected_easting, expected_northing = reference.transform(
    longitude, latitude, errcheck=True
)

stream = cp.cuda.Stream(non_blocking=True)
with Transformer.from_crs(4326, 32631, always_xy=True) as transformer:
    with stream:
        device_longitude = cp.asarray(longitude)
        device_latitude = cp.asarray(latitude)
        easting, northing, status = transformer.transform_device(
            device_longitude, device_latitude, return_status=True, stream=stream
        )

easting, northing, status = map(cp.asnumpy, (easting, northing, status))
np.testing.assert_array_equal(status, [RowStatus.OK, RowStatus.OK])
error_metres = np.hypot(easting - expected_easting, northing - expected_northing)
assert np.all(np.isfinite(error_metres)) and np.all(error_metres <= 1e-6), error_metres
print("easting (m):", easting)
print("northing (m):", northing)
print("status:", [RowStatus(int(value)).name for value in status])
print(f"Checked against pyproj PROJ {pyproj.proj_version_str}: max error <= 1e-6 m")
