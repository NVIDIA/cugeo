-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare zone.z_boundary Point
WITH cells AS (SELECT z_zonekey, ST_Buffer(ST_GeomFromWKB(z_boundary), 0.5) AS shape FROM zone)
SELECT t.t_tripkey, cells.z_zonekey FROM trip t JOIN cells
ON ST_Contains(cells.shape, ST_GeomFromWKB(t.t_pickuploc));
