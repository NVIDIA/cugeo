-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trips picked up inside an Arizona box
SELECT COUNT(*) AS trips, AVG(t.t_fare) AS avg_fare
FROM trip t
WHERE ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-114.8 31.3, -109.0 31.3, -109.0 37.0, -114.8 37.0, -114.8 31.3))'))
