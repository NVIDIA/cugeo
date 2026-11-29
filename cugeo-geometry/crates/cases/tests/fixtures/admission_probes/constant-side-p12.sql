-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT COUNT(*) AS n FROM s JOIN customer cu ON s.c = cu.c_custkey WHERE ST_DWithin(s.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45) AND s.f > (SELECT MIN(u.f) FROM s u)
