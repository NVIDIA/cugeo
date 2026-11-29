-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Coordinates of the first 20 trips
SELECT t.t_tripkey, ST_X(ST_GeomFromWKB(t.t_pickuploc)) AS px, ST_Y(ST_GeomFromWKB(t.t_pickuploc)) AS py, ST_X(ST_GeomFromWKB(t.t_dropoffloc)) AS dx, ST_Y(ST_GeomFromWKB(t.t_dropoffloc)) AS dy
FROM trip t
WHERE t.t_tripkey < 21
ORDER BY t.t_tripkey
