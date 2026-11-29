-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

SELECT COUNT(*) AS buildings,
       SUM(ST_Area(ST_Buffer(ST_GeomFromWKB(b.b_boundary), 0.001, 'mitre_limit=garbage'))) AS buffered_area
FROM building b
