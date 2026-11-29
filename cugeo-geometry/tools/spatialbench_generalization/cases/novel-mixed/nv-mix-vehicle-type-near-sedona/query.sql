-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Average fare by vehicle type for pickups near Sedona
SELECT v.v_type, AVG(t.t_fare) AS avg_fare, COUNT(*) AS trips
FROM trip t JOIN vehicle v ON t.t_vehiclekey = v.v_vehiclekey
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
GROUP BY v.v_type
ORDER BY trips DESC, v.v_type ASC
LIMIT 20
