-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, z.z_zonekey, ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 0.0001) AS near FROM trip t, zone z WHERE ST_DWithin(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc), 0.5) ORDER BY t.t_tripkey, z.z_zonekey;
