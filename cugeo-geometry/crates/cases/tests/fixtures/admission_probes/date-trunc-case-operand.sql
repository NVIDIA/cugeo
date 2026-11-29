-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t.t_tripkey, date_trunc('week', CASE WHEN t.t_tripkey > 3 THEN t.t_pickuptime END) AS d, date_trunc('day', COALESCE(t.t_pickuptime, t.t_dropofftime)) AS e FROM trip t ORDER BY t.t_tripkey LIMIT 5
