-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickups in the South Pacific
SELECT DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-140.0 -45.0)'), 0.001)
GROUP BY DATE_TRUNC('month', t.t_pickuptime)
ORDER BY month
