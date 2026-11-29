-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickups in three Arizona counties
SELECT z.z_name, DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_name IN ('Coconino County', 'Yavapai County', 'Maricopa County')
GROUP BY z.z_name, DATE_TRUNC('month', t.t_pickuptime)
ORDER BY z.z_name, month
