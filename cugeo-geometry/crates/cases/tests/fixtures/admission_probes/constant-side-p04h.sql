-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT z.z_zonekey, COUNT(*) AS n FROM s JOIN zone z ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) WHERE s.f > (SELECT MIN(u.f) FROM s u WHERE ST_DWithin(u.h, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)) GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50
