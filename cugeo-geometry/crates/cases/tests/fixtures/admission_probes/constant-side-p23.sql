-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH bb AS (SELECT b.b_buildingkey AS k, ST_GeomFromWKB(b.b_boundary) AS g FROM building b) SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) WHERE z.z_zonekey > (SELECT MIN(bb.k) FROM bb) GROUP BY z.z_zonekey ORDER BY n DESC, z.z_zonekey LIMIT 50
