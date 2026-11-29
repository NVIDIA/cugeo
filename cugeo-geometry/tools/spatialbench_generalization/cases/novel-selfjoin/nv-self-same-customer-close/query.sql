-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Repeat pickups: same customer, pickups within ~100 m, different trips (Sedona area)
SELECT COUNT(*) AS repeat_pairs
FROM trip a JOIN trip c
  ON a.t_custkey = c.t_custkey
 AND a.t_tripkey < c.t_tripkey
 AND ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(c.t_pickuploc), 0.001)
WHERE ST_DWithin(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 1.0)
