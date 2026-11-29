-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q2; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Trips ending in Yavapai County
SELECT COUNT(*) AS trips_ending_in_yavapai
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_dropoffloc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Yavapai County' LIMIT 1))
