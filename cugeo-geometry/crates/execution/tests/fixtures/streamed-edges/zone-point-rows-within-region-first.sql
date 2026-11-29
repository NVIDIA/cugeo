-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT z.z_zonekey, COUNT(*) AS n FROM trip t, zone z WHERE ST_Within(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)) GROUP BY z.z_zonekey ORDER BY z.z_zonekey;
