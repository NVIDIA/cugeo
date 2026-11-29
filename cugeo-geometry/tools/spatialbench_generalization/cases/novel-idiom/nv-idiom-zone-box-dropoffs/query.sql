-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q6; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Zone statistics for dropoffs in zones touching a Phoenix box
SELECT
   z.z_zonekey, z.z_name,
   COUNT(t.t_tripkey) AS total_dropoffs, AVG(t.t_distance) AS avg_distance,
   AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration
FROM trip t, zone z
WHERE ST_Intersects(ST_GeomFromText('POLYGON((-112.3240 33.2984, -111.8240 33.2984, -111.8240 33.5984, -112.3240 33.5984, -112.3240 33.2984))'), ST_GeomFromWKB(z.z_boundary))
 AND ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(z.z_boundary))
GROUP BY z.z_zonekey, z.z_name
ORDER BY total_dropoffs DESC, z.z_zonekey ASC
