-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT z.z_zonekey, COUNT(*) AS n FROM trip t JOIN zone z ON ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 0.05) GROUP BY z.z_zonekey ORDER BY z.z_zonekey;
