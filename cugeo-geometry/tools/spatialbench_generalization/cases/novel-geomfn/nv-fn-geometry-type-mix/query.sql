-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Polygon vs multipolygon zones per subtype
SELECT z.z_subtype, ST_GeometryType(ST_GeomFromWKB(z.z_boundary)) AS gtype, COUNT(*) AS zones
FROM zone z
GROUP BY z.z_subtype, ST_GeometryType(ST_GeomFromWKB(z.z_boundary))
ORDER BY z.z_subtype, gtype
