-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q7; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT
   t.t_tripkey,
   t.t_distance AS reported_distance_m,
   ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009 AS line_distance_m,
   t.t_distance / NULLIF(ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc))) / 0.000009, 0) AS detour_ratio
FROM trip t
ORDER BY detour_ratio DESC NULLS LAST, reported_distance_m DESC, t.t_tripkey ASC
LIMIT 100
