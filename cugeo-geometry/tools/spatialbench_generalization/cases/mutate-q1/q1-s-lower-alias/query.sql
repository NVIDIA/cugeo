-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q1; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

select
   trips.t_tripkey, ST_X(ST_GeomFromWKB(trips.t_pickuploc)) AS lon, ST_Y(ST_GeomFromWKB(trips.t_pickuploc)) AS lat, trips.t_pickuptime,
   ST_Distance(ST_GeomFromWKB(trips.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)')) AS d
from trip trips
where ST_DWithin(ST_GeomFromWKB(trips.t_pickuploc), ST_GeomFromText('POINT (-111.7610 34.8697)'), 0.45)
order by d ASC, trips.t_tripkey ASC
limit 100
