-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q9; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

WITH b1 AS (SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom FROM building),
     b2 AS (SELECT b_buildingkey AS id, ST_GeomFromWKB(b_boundary) AS geom FROM building)
SELECT COUNT(*) AS intersecting_pairs
FROM b1 JOIN b2 ON b1.id < b2.id AND ST_Intersects(b1.geom, b2.geom)
