-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q2; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

-- Trips starting in Maricopa County
SELECT COUNT(*) AS trips_in_maricopa
FROM trip t
WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(z.z_boundary) FROM zone z WHERE z.z_name = 'Maricopa County' LIMIT 1))
