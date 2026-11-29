-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups exactly at trip 1's pickup location
SELECT COUNT(*) AS pickups
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), (SELECT ST_GeomFromWKB(s.t_pickuploc) FROM trip s WHERE s.t_tripkey = 1), 0.0)
