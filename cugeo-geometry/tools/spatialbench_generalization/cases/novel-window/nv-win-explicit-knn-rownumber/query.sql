-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q12; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Three nearest buildings (within ~5 km) for the first 200 trips
WITH cand AS (
  SELECT t.t_tripkey, b.b_buildingkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) AS d,
         ROW_NUMBER() OVER (PARTITION BY t.t_tripkey ORDER BY ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary)) ASC, b.b_buildingkey ASC) AS rn
  FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.045)
  WHERE t.t_tripkey < 201
)
SELECT t_tripkey, b_buildingkey, d
FROM cand
WHERE rn < 4
ORDER BY t_tripkey, rn
