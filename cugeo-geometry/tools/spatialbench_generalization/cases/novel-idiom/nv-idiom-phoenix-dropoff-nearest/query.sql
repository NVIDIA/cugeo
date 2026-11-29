-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q1; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- 100 dropoffs closest to downtown Phoenix within ~11 km
SELECT
   t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_dropoffloc)) AS dropoff_lon, ST_Y(ST_GeomFromWKB(t.t_dropoffloc)) AS dropoff_lat, t.t_dropofftime,
   ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (-112.0740 33.4484)')) AS distance_to_center
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromText('POINT (-112.0740 33.4484)'), 0.1)
ORDER BY distance_to_center ASC, t.t_tripkey ASC
LIMIT 100
