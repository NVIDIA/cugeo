-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM (
  SELECT 1 FROM trip a CROSS JOIN LATERAL (
    SELECT 1 FROM trip b
    ORDER BY ST_GeomFromWKB(a.t_pickuploc) <-> ST_GeomFromWKB(b.t_dropoffloc)
    LIMIT 2
  ) AS n
  LIMIT 5
) AS limited;
