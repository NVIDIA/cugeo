-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings fully inside a county, per country
SELECT z.z_country, COUNT(*) AS buildings
FROM building b JOIN zone z ON ST_Within(ST_GeomFromWKB(b.b_boundary), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_subtype = 'county'
GROUP BY z.z_country
ORDER BY buildings DESC, z.z_country ASC
LIMIT 20
