-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n, SUM(a.t_fare) AS fare FROM trip a JOIN trip b ON a.t_tripkey = b.t_tripkey WHERE ST_DWithin(ST_GeomFromWKB(b.t_dropoffloc), ST_GeomFromWKB(a.t_pickuploc), 0.02) AND a.t_fare > 5
