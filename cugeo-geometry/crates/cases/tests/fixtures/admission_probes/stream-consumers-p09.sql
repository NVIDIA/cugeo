-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH zz AS (SELECT z.z_zonekey AS k, z.z_name AS nm, ST_GeomFromWKB(z.z_boundary) AS b FROM zone z) SELECT a.k, COUNT(*) AS n FROM trip t JOIN zz a ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), a.b) JOIN zz c ON a.k = c.k GROUP BY a.k ORDER BY n DESC, a.k LIMIT 50
