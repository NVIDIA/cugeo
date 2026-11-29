-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT a.c, COUNT(*) AS n FROM s a JOIN s b ON a.c = b.c WHERE a.k < 3000 AND ST_DWithin(b.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45) GROUP BY a.c ORDER BY n DESC, a.c LIMIT 50
