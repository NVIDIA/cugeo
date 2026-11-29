-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- declare trip.t_dropoffloc Point
SELECT t.t_tripkey, CASE WHEN t.t_fare > 10 THEN ST_GeomFromWKB(t.t_dropoffloc) END AS g FROM trip t ORDER BY t.t_tripkey LIMIT 5
