-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- For Coconino pickups, the building nearest to each dropoff
SELECT t.t_tripkey, b.b_buildingkey, ST_Distance(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary)) AS d
FROM trip t
JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
JOIN building b ON ST_KNN(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(b.b_boundary), 1, FALSE)
WHERE z.z_name = 'Coconino County'
ORDER BY d DESC, t.t_tripkey ASC
LIMIT 30
