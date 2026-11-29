-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q8; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Buildings with the most dropoffs within ~100 m
SELECT b.b_buildingkey, b.b_name, COUNT(*) AS nearby_dropoff_count
FROM trip t JOIN building b ON ST_DWithin(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 0.0009)
GROUP BY b.b_buildingkey, b.b_name
ORDER BY nearby_dropoff_count DESC, b.b_buildingkey ASC
LIMIT 100
