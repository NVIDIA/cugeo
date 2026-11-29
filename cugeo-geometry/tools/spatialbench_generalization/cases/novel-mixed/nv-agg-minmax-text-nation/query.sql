-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- MIN/MAX(text) are text in PostgreSQL, ordered by the profile's C collation (UTF-8 byte order): addresses mix
-- case, digits, spaces and commas, so a locale-aware order picks different extremes. No ORDER BY: text sort keys
-- are outside the admitted sort types, so the rows are graded as a bag.
SELECT
   c.c_nation, MIN(c.c_address) AS first_address, MAX(c.c_address) AS last_address, COUNT(*) AS customers
FROM customer c
GROUP BY c.c_nation
