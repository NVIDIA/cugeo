-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Drivers with the widest pickup coverage
SELECT t.t_driverkey, ST_Area(ST_ConvexHull(ST_Collect(ARRAY_AGG(ST_GeomFromWKB(t.t_pickuploc))))) AS hull_area, COUNT(*) AS trips
FROM trip t
GROUP BY t.t_driverkey
ORDER BY hull_area DESC, t.t_driverkey ASC
LIMIT 20
