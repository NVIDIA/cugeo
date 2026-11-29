-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH t AS (SELECT t_tripkey, ST_GeomFromWKB(t_pickuploc) AS g FROM trip WHERE t_tripkey < 2000), bb AS (SELECT d.m AS m, j.k AS k, j.bg AS bg FROM (SELECT MAX(bc.b_buildingkey) AS m FROM building bc) d CROSS JOIN (SELECT b.b_buildingkey AS k, ST_GeomFromWKB(b.b_boundary) AS bg FROM building b JOIN building b2 ON b.b_buildingkey = b2.b_buildingkey) j WHERE j.k > 3) SELECT COUNT(*) AS n, SUM(bb.k) AS ks FROM t JOIN bb ON ST_KNN(t.g, bb.bg, 3, FALSE)
