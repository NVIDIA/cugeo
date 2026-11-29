-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q10; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT
   b.b_buildingkey, b.b_name, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration,
   AVG(t.t_distance) AS avg_distance, COUNT(t.t_tripkey) AS num_trips
FROM building b LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary))
GROUP BY b.b_buildingkey, b.b_name
ORDER BY avg_duration DESC NULLS LAST, b.b_buildingkey ASC
LIMIT 100
