-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_custkey, COUNT(*) AS n, SUM(t.t_fare) AS fare, MAX(t.t_distance) AS d
FROM trip t
GROUP BY t.t_custkey
HAVING COUNT(*) > 1000000
