-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_custkey, SUM(CAST(t.t_fare AS DOUBLE PRECISION) * CAST(1e307 AS DOUBLE PRECISION)) AS s
FROM trip t GROUP BY t.t_custkey
