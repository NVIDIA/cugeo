-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
SELECT ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_pickuploc)) AS w, COUNT(*) AS n FROM trip t GROUP BY ST_Within(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_pickuploc)) ORDER BY w;
