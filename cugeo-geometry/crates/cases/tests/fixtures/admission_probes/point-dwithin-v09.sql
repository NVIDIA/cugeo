-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t) SELECT a.c, COUNT(*) AS n FROM s a JOIN s b ON a.c = b.c AND a.k <> b.k WHERE ST_DWithin(a.h, b.g, 0.01) AND a.c < 200 GROUP BY a.c ORDER BY n DESC, a.c LIMIT 20
