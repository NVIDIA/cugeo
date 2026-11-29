-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Monthly trips in the Southwest whose tip lies strictly inside a band. Both literals have scale 6 against a
-- Decimal(15,5) column: truncating, rounding or mis-scaling either literal changes every month's count.
SELECT
   DATE_TRUNC('month', t.t_pickuptime) AS pickup_month, COUNT(*) AS band_trips,
   MIN(t.t_tip) AS min_tip, MAX(t.t_tip) AS max_tip
FROM trip t
WHERE ST_DWithin(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-125.0 25.0, -100.0 25.0, -100.0 42.0, -125.0 42.0, -125.0 25.0))'), 0.01)
  AND t.t_tip > 0.000015 AND t.t_tip < 0.000035
GROUP BY pickup_month
ORDER BY pickup_month
