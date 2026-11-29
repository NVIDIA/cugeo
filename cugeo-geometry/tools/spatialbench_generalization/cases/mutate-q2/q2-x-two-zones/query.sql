-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q2; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

SELECT z.z_name, COUNT(*) AS n
FROM trip t JOIN zone z ON ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_name IN ('Coconino County', 'Yavapai County')
GROUP BY z.z_name
ORDER BY z.z_name
