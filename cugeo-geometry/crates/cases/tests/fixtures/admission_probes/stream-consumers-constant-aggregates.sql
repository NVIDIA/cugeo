-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT a.n, b.m FROM (SELECT COUNT(*) AS n FROM trip) a CROSS JOIN (SELECT MAX(t_fare) AS m FROM trip) b
