-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT id, raw, ST_X(cleared) AS x, ST_Y(labeled) AS y
FROM (
    SELECT t_tripkey AS id, t_pickuploc AS raw,
           ST_GeomFromWKB(t_pickuploc, 0) AS cleared,
           ST_GeomFromWKB(t_pickuploc, 4326) AS labeled
    FROM trip
) projected
ORDER BY id
