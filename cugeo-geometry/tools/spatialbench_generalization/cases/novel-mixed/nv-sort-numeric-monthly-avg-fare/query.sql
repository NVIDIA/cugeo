-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Numeric TOP_K: AVG(numeric(15,5)) is numeric in PostgreSQL and orders by the value rounded to numeric_div's scale.
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, AVG(t.t_fare) AS avg_fare, COUNT(*) AS trips
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-125 24, -66 24, -66 50, -125 50, -125 24))'))
GROUP BY pickup_month
ORDER BY avg_fare DESC, pickup_month
LIMIT 10
