-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q2; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

WITH coconino AS (
    SELECT ST_GeomFromWKB(z.z_boundary) AS geom FROM zone z WHERE z.z_name = 'Coconino County' LIMIT 1
)
SELECT COUNT(*) AS trips_within_coconino_county
FROM trip t, coconino p, coconino d
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), p.geom)
  AND ST_Intersects(ST_GeomFromWKB(t.t_dropoffloc), d.geom)
