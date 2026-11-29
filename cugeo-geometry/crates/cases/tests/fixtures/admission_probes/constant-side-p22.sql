-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT s.c, COUNT(*) AS n FROM s JOIN zone z ON ST_Intersects(s.g, ST_GeomFromWKB(z.z_boundary)) WHERE s.f > (SELECT MIN(u.f) FROM s u) GROUP BY s.c ORDER BY n DESC, s.c LIMIT 10
