-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly pickups within 0.2 degrees of Sedona using a distance comparison
SELECT DATE_TRUNC('month', t.t_pickuptime) AS month, COUNT(*) AS pickups
FROM trip t
WHERE ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)')) < 0.2
GROUP BY DATE_TRUNC('month', t.t_pickuptime)
ORDER BY month
