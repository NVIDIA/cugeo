-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, COUNT(*) AS n, SUM(t.t_fare) AS fare
FROM trip t
GROUP BY t.t_tripkey
HAVING COUNT(*) > 1
