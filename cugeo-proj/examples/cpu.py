# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np

from cugeo.proj import Transformer

transformer = Transformer.from_crs("EPSG:4326", "EPSG:32631", always_xy=True)
easting, northing, status = transformer.transform(
    np.array([3.0, 6.0]), np.array([0.0, 45.0]), return_status=True
)
print(easting, northing, status)
print(transformer.explain())
