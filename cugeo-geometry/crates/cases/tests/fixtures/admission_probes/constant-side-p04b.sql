-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT z.z_zonekey, COUNT(*) AS n, SUM(s.f) AS fares FROM s JOIN zone z ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) WHERE s.f < (SELECT MAX(u.f) FROM s u WHERE u.c > 100) AND s.c < 5000 GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50
