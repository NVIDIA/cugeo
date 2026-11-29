-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q3; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Q3 structural variant: two grouping keys with COUNT/AVG/AVG
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, t.t_vehiclekey AS vehicle, COUNT(t.t_tripkey) AS total_trips,
   AVG(t.t_distance) AS avg_distance, AVG(t.t_fare) AS avg_fare
FROM trip t
WHERE ST_DWithin(
             ST_GeomFromWKB(t.t_pickuploc),
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'),
             0.045
     )
GROUP BY pickup_month, vehicle
ORDER BY pickup_month, vehicle
