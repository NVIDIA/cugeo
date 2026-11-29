-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

-- Trips starting in a Phoenix box
SELECT COUNT(*) AS trips_in_box
FROM trip t
WHERE ST_Intersects(ST_GeomFromWKB(t.t_pickuploc), ST_GeomFromText('POLYGON((-112.3240 33.2984, -111.8240 33.2984, -111.8240 33.5984, -112.3240 33.5984, -112.3240 33.2984))'))
