-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, z.z_zonekey, ST_Covers(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary)) AS covers, ST_CoveredBy(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)) AS covered_by FROM trip t, zone z WHERE ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)) ORDER BY t.t_tripkey, z.z_zonekey;
