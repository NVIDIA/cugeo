-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS trips,
       SUM(ST_Area(ST_Buffer(ST_GeomFromWKB(t.t_pickuploc), 0.001, 'mitre_limit=garbage'))) AS buffered_area
FROM trip t
