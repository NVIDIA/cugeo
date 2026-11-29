-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n, SUM(zz.k) AS ks FROM trip t JOIN (SELECT j.k AS k, j.zg AS zg FROM (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS zg FROM zone z JOIN zone z2 ON z.z_zonekey = z2.z_zonekey) j WHERE j.k < (SELECT MAX(zc.z_zonekey) FROM zone zc)) zz ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), zz.zg)
