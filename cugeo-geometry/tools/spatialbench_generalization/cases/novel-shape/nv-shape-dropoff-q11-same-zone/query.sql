-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trips that start and end in the same zone
SELECT COUNT(*) AS same_zone_trips
FROM trip t
JOIN zone p ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(p.z_boundary))
JOIN zone d ON ST_Within(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(d.z_boundary))
WHERE p.z_zonekey = d.z_zonekey
