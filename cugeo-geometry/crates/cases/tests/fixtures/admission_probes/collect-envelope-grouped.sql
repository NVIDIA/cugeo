-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT z.z_region, COUNT(*) AS n, ST_Envelope(ST_Collect(ST_GeomFromWKB(t.t_pickuploc))) AS geom
FROM trip t JOIN zone z ON ST_Contains(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(t.t_pickuploc))
GROUP BY z.z_region HAVING ST_XMax(ST_Envelope(ST_Collect(ST_GeomFromWKB(t.t_pickuploc)))) > 0;
