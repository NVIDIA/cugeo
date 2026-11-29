-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t), x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c) SELECT z.z_zonekey, SUM(x.m) AS n FROM s JOIN zone z ON ST_Within(s.g, ST_GeomFromWKB(z.z_boundary)) JOIN x ON s.c = x.c GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50
