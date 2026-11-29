-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare zone.z_boundary Polygon|MultiPolygon
SELECT z.z_zonekey, ST_NPoints(CASE WHEN z.z_zonekey > 3 THEN CASE WHEN z.z_zonekey > 7 THEN ST_Centroid(ST_GeomFromWKB(z.z_boundary)) ELSE NULL END ELSE ST_Envelope(ST_GeomFromWKB(z.z_boundary)) END) AS n FROM zone z WHERE ST_IsEmpty(CASE WHEN z.z_zonekey > 1 THEN ST_GeomFromWKB(z.z_boundary) END) IS NOT TRUE
