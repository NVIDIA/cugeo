-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q11; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT pickup_zone.z_zonekey, COUNT(*) AS cross_zone_trips
FROM trip t
JOIN zone pickup_zone ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(pickup_zone.z_boundary))
JOIN zone dropoff_zone ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(dropoff_zone.z_boundary))
WHERE pickup_zone.z_zonekey != dropoff_zone.z_zonekey
GROUP BY pickup_zone.z_zonekey
ORDER BY cross_zone_trips DESC, pickup_zone.z_zonekey ASC
LIMIT 100
