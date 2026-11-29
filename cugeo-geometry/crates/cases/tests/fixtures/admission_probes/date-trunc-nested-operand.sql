-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT date_trunc('day', date_trunc('month', t.t_pickuptime)) AS d, count(*) AS n FROM trip t GROUP BY 1 ORDER BY 1
