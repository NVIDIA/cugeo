-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickup extent per customer region
SELECT c.c_region, MIN(ST_X(ST_GeomFromWKB(t.t_pickuploc))) AS xmin, MAX(ST_X(ST_GeomFromWKB(t.t_pickuploc))) AS xmax,
       MIN(ST_Y(ST_GeomFromWKB(t.t_pickuploc))) AS ymin, MAX(ST_Y(ST_GeomFromWKB(t.t_pickuploc))) AS ymax
FROM trip t JOIN customer c ON t.t_custkey = c.c_custkey
GROUP BY c.c_region
ORDER BY c.c_region
