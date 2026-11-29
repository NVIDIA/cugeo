-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t_custkey, MIN(t_pickuploc) AS lo, MAX(t_dropoffloc) AS hi, COUNT(*) AS n FROM trip GROUP BY t_custkey
