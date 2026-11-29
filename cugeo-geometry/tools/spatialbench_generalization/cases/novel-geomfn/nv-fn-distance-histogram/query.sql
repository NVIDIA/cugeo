-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Distribution of straight-line trip lengths in 0.01 degree buckets
SELECT FLOOR(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc)) / 0.01) AS bucket, COUNT(*) AS trips
FROM trip t
GROUP BY FLOOR(ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc)) / 0.01)
ORDER BY bucket
LIMIT 50
