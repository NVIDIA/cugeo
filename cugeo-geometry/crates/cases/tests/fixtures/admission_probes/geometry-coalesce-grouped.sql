-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare trip.t_dropoffloc Point
SELECT ST_IsEmpty(COALESCE(ST_GeomFromWKB(t.t_dropoffloc), ST_GeomFromWKB(t.t_pickuploc))) AS e, COUNT(*) AS n FROM trip t GROUP BY e ORDER BY e
