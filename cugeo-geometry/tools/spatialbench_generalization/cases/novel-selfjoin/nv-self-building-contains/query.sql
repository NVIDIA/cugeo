-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Buildings that contain another building
SELECT COUNT(*) AS nested_pairs
FROM building a JOIN building c
  ON a.b_buildingkey <> c.b_buildingkey
 AND ST_Contains(ST_GeomFromWKB(a.b_boundary), ST_GeomFromWKB(c.b_boundary))
