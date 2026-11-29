-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g FROM trip t) SELECT a.n, b.m FROM (SELECT COUNT(*) AS n FROM s WHERE ST_DWithin(s.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)) a CROSS JOIN (SELECT MAX(s.f) AS m FROM s) b
