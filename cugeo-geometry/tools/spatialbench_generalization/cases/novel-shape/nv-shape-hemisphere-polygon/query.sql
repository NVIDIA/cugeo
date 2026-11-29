-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Pickups in the western hemisphere
SELECT COUNT(*) AS pickups
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-180 -90, 0 -90, 0 90, -180 90, -180 -90))'))
