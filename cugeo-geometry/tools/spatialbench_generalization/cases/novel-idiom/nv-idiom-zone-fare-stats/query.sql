-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q10; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Zones with the highest average fare
SELECT
   z.z_zonekey, z.z_name AS pickup_zone, AVG(t.t_fare) AS avg_fare,
   AVG(t.t_tip) AS avg_tip, COUNT(t.t_tripkey) AS num_trips
FROM zone z LEFT JOIN trip t ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY avg_fare DESC NULLS LAST, z.z_zonekey ASC
LIMIT 100
