-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT d.owner, DATE_TRUNC('week', f.seen_at) AS wk, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(f.where_wkb))))) AS roamed, COUNT(*) AS fixes
FROM fixes64 f JOIN devices64 d ON f.device = d.id
GROUP BY d.owner, wk HAVING COUNT(*) >= 3 ORDER BY roamed DESC, d.owner ASC, wk ASC LIMIT 25
