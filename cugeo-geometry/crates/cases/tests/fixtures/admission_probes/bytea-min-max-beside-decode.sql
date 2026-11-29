-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT z.z_zonekey, MIN(t.t_dropoffloc) AS lo, MAX(t.t_dropoffloc) AS hi FROM trip t JOIN zone z ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc)) GROUP BY z.z_zonekey
