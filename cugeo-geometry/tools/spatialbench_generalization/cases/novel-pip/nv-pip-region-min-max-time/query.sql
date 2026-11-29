-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- First and last pickup time in each Arizona zone
SELECT z.z_zonekey, z.z_name, MIN(t.t_pickuptime) AS first_pickup, MAX(t.t_pickuptime) AS last_pickup
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE z.z_region = 'US-AZ'
GROUP BY z.z_zonekey, z.z_name
ORDER BY z.z_zonekey
