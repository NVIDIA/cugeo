-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- 10 pickups closest to downtown Phoenix
SELECT t.t_tripkey, ST_Distance(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POINT (-112.0740 33.4484)')) AS d
FROM trip t
ORDER BY d ASC, t.t_tripkey ASC
LIMIT 10
