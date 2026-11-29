-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS n FROM (
  SELECT 1 FROM trip a JOIN zone z
    ON ST_KNN(ST_GeomFromWKB(a.t_pickuploc), ST_GeomFromWKB(z.z_boundary), 3, FALSE)
  LIMIT 5
) AS limited;
