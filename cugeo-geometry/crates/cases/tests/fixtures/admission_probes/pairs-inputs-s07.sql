-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM (SELECT a.t_tripkey AS k, ST_GeomFromWKB(a.t_pickuploc) AS g, d.m AS m FROM trip a JOIN trip b ON a.t_tripkey = b.t_tripkey CROSS JOIN (SELECT COUNT(*) AS m FROM zone zc) d) p JOIN (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS zg, e.m AS m FROM zone z JOIN zone z2 ON z.z_zonekey = z2.z_zonekey CROSS JOIN (SELECT COUNT(*) AS m FROM zone zd) e) zz ON ST_Intersects(p.g, zz.zg)
