-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Mean straight-line trip length per vehicle type
SELECT v.v_type, AVG(ST_Length(ST_MakeLine(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc)))) AS mean_len, COUNT(*) AS trips
FROM trip t JOIN vehicle v ON t.t_vehiclekey = v.v_vehiclekey
GROUP BY v.v_type
ORDER BY mean_len DESC, v.v_type ASC
LIMIT 20
