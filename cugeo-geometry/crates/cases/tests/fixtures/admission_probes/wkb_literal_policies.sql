-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT t_tripkey, t_pickuploc,
       ST_GeomFromWKB(t_pickuploc, 0) AS cleared,
       ST_GeomFromWKB(t_pickuploc, 4326) AS labeled
FROM trip
ORDER BY t_tripkey
