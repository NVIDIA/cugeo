-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q1; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT b.b_buildingkey, b.b_name,
   ST_Distance(ST_GeomFromWKB(b.b_boundary), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS distance_to_center
FROM building b
WHERE ST_DWithin(ST_GeomFromWKB(b.b_boundary), ST_GeomFromText('POINT (-111.7610 34.8697)'), 5.0)
ORDER BY distance_to_center ASC, b.b_buildingkey ASC
LIMIT 100
