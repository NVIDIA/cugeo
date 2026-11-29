-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q8; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Average fare of pickups near each building (~500 m)
SELECT b.b_buildingkey, AVG(t.t_fare) AS avg_fare, COUNT(*) AS pickups
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(b.b_boundary), 0.0045)
GROUP BY b.b_buildingkey
ORDER BY pickups DESC, b.b_buildingkey ASC
LIMIT 30
