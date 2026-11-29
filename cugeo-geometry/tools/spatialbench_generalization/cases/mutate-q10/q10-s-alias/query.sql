-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q10; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

select
   zz.z_zonekey, zz.z_name AS pickup_zone, AVG(tt.t_dropofftime - tt.t_pickuptime) AS avg_duration,
   AVG(tt.t_distance) AS avg_distance, COUNT(tt.t_tripkey) AS n
FROM zone zz LEFT JOIN trip tt ON ST_Within(ST_GeomFromWKB(tt.t_pickuploc), ST_GeomFromWKB(zz.z_boundary))
group by zz.z_zonekey, zz.z_name
ORDER BY avg_duration DESC NULLS LAST, zz.z_zonekey ASC
LIMIT 100
