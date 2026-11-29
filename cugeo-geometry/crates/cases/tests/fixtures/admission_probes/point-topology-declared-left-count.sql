-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_pickuploc Point
-- declare trip.t_dropoffloc Point
SELECT a.t_tripkey, COUNT(b.t_tripkey) AS n FROM trip a LEFT JOIN trip b ON ST_CoveredBy(ST_GeomFromWKB(b.t_dropoffloc), ST_GeomFromWKB(a.t_pickuploc)) GROUP BY a.t_tripkey ORDER BY a.t_tripkey;
