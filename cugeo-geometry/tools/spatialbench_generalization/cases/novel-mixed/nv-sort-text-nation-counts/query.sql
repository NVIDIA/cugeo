-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Text SORT over aggregate groups: customers per nation, nations in descending byte order.
SELECT c.c_nation, COUNT(*) AS customers
FROM customer c
GROUP BY c.c_nation
ORDER BY c.c_nation DESC
