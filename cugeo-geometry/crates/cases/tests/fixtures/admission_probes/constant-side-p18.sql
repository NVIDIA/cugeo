-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH zz AS (SELECT z.z_zonekey AS k, ST_GeomFromWKB(z.z_boundary) AS b FROM zone z) SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) WHERE a.k > (SELECT MIN(y.k) FROM zz y) GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50
