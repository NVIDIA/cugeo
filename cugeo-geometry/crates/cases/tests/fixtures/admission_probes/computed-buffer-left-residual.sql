-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare zone.z_boundary Point
SELECT t.t_tripkey, z.z_zonekey FROM zone z LEFT JOIN trip t
ON t.t_tripkey = z.z_zonekey
AND ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_Buffer(ST_GeomFromWKB(z.z_boundary), 0.5));
