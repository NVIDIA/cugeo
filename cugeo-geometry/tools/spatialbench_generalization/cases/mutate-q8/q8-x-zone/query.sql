-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q8; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT z.z_zonekey, z.z_name, COUNT(*) AS nearby_pickup_count
FROM trip t JOIN zone z ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 0.0045)
GROUP BY z.z_zonekey, z.z_name
ORDER BY nearby_pickup_count DESC, z.z_zonekey ASC
LIMIT 100
