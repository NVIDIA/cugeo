-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH r AS (SELECT t.t_custkey AS who, t.t_tip AS tip, ST_GeomFromWKB(t.t_pickuploc) AS at, ST_GeomFromWKB(t.t_dropoffloc) AS to_ FROM trip t) SELECT y.z_name, SUM(r.tip) AS tips FROM zone y JOIN r ON ST_Contains(ST_GeomFromWKB(y.z_boundary), r.at) WHERE r.tip < (SELECT MAX(q.tip) FROM r q WHERE q.who < 1000) GROUP BY y.z_name ORDER BY tips DESC, y.z_name LIMIT 20
