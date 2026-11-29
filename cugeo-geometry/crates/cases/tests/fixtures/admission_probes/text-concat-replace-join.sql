-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT z.z_name || '/' || replace(b.b_name, ' ', '_') AS k, COUNT(*) AS n FROM zone z JOIN building b ON ST_Intersects(ST_GeomFromWKB(z.z_boundary), ST_GeomFromWKB(b.b_boundary)) GROUP BY z.z_name || '/' || replace(b.b_name, ' ', '_')
