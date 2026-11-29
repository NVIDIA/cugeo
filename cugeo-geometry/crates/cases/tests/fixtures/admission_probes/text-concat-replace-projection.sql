-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT c.c_custkey, replace(c.c_name || ' ' || COALESCE(c.c_nation, '') || ' ' || c.c_region, '  ', ' ') AS label FROM customer c WHERE replace(c.c_phone, '-', '') <> c.c_phone || 'x' ORDER BY c.c_custkey LIMIT 10
