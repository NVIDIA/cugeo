-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT z.z_zonekey, COUNT(*) AS n FROM s a JOIN zone z ON ST_Within(a.g, ST_GeomFromWKB(z.z_boundary)) JOIN s b ON a.k = b.k JOIN zone y ON ST_Within(b.h, ST_GeomFromWKB(y.z_boundary)) WHERE z.z_zonekey <> y.z_zonekey GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50
