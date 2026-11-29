-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups that fall in at least one microhood
SELECT COUNT(*) AS pickups_in_microhoods
FROM trip t
WHERE EXISTS (
  SELECT 1 FROM zone z
  WHERE z.z_subtype = 'microhood' AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)))
