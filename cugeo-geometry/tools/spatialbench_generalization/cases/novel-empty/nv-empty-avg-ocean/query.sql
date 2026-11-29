-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Average fare of pickups in the South Pacific
SELECT COUNT(t.t_tripkey) AS trips, AVG(t.t_fare) AS avg_fare, AVG(t.t_dropofftime - t.t_pickuptime) AS avg_duration
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-140.0 -45.0)'), 0.001)
