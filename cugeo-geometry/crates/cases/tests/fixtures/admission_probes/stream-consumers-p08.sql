-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH s AS (SELECT t.t_tripkey AS k, t.t_custkey AS c, t.t_fare AS f, ST_GeomFromWKB(t.t_pickuploc) AS g, ST_GeomFromWKB(t.t_dropoffloc) AS h FROM trip t), x AS (SELECT s.c AS c, MAX(s.f) AS m FROM s WHERE ST_DWithin(s.g, ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45) GROUP BY s.c) SELECT COUNT(*) AS n FROM s JOIN x ON s.c = x.c WHERE s.f >= x.m
