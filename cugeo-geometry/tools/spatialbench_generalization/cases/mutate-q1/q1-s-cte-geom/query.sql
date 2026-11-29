-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q1; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

WITH p AS (SELECT t_tripkey, t_pickuptime, ST_GeomFromWKB(t_pickuploc) AS g FROM trip)
SELECT p.t_tripkey, ST_X(p.g) AS pickup_lon, ST_Y(p.g) AS pickup_lat, p.t_pickuptime,
   ST_Distance(p.g, ST_GeomFromText('POINT (-111.7610 34.8697)')) AS distance_to_center
FROM p
WHERE ST_DWithin(p.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
ORDER BY distance_to_center ASC, p.t_tripkey ASC
LIMIT 100
