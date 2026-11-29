-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Longest straight-line trips
SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromWKB(t.t_dropoffloc)) AS straight
FROM trip t
ORDER BY straight DESC, t.t_tripkey ASC
LIMIT 20
