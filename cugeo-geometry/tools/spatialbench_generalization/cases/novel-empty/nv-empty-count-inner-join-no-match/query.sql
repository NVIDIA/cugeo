-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trips before the data starts, counted through zones
SELECT COUNT(*) AS trips
FROM trip t JOIN zone z ON ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(z.z_boundary))
WHERE t.t_pickuptime < TIMESTAMP '1980-01-01 00:00:00'
