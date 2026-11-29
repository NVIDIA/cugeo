-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pairs of distinct buildings closer than ~50 m
SELECT COUNT(*) AS close_pairs
FROM building b1 JOIN building b2
  ON b1.b_buildingkey < b2.b_buildingkey
 AND ST_DWithin(ST_GeomFromWKB(b1.b_boundary), ST_GeomFromWKB(b2.b_boundary), 0.00045)
