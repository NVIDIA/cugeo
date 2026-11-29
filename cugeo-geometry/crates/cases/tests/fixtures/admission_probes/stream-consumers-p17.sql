-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f FROM trip t), x AS (SELECT s.c AS c, COUNT(*) AS m FROM s GROUP BY s.c), y AS (SELECT s.c AS c, MAX(s.f) AS mf FROM s GROUP BY s.c) SELECT COUNT(*) AS n, SUM(x.m) AS total FROM x JOIN y ON x.c = y.c
