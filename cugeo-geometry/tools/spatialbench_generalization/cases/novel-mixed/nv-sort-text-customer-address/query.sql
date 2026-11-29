-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Text TOP_K: addresses mix case, digits, spaces and commas, so PostgreSQL's C collation (UTF-8 byte order) and a
-- locale-aware order disagree on the first rows. The key is unique per customer after c_custkey.
SELECT c.c_custkey, c.c_address
FROM customer c
ORDER BY c.c_address, c.c_custkey
LIMIT 50
