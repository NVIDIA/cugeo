-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups not covered by any county polygon
SELECT COUNT(*) AS uncovered_pickups
FROM trip t
WHERE NOT EXISTS (
  SELECT 1 FROM zone z
  WHERE z.z_subtype = 'county' AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))
