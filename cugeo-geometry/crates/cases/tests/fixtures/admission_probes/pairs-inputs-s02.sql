-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n, SUM(z.z_zonekey) AS ks FROM (SELECT a.t_tripkey AS k, ST_GeomFromWKB(a.t_pickuploc) AS g, d.m AS m FROM trip a JOIN trip b ON a.t_tripkey = b.t_tripkey CROSS JOIN (SELECT COUNT(*) AS m FROM zone zc) d) p JOIN zone z ON ST_Intersects(p.g, ST_GeomFromWKB(z.z_boundary))
