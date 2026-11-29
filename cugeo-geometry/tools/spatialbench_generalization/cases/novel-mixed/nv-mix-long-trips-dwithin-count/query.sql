-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q3; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Long (> 2h) trips starting near the Sedona box
SELECT COUNT(*) AS long_trips, AVG(t.t_distance) AS avg_distance
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'), 0.045)
  AND t.t_dropofftime - t.t_pickuptime > INTERVAL '2 hours'
