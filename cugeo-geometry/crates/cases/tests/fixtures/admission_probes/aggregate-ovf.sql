-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_custkey, MAX(CASE WHEN t.t_tripkey > 1000 THEN (ST_X(ST_GeomFromWKB(t.t_pickuploc)) + 1.7e308::float8) + 1.7e308::float8 ELSE 0.0::float8 END) AS v FROM trip t GROUP BY t.t_custkey
