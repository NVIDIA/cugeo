-- SPDX-FileCopyrightText: Copyright 2025-2026 The Apache Software Foundation
-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0
-- Modified from Apache Sedona SpatialBench Q3; see cugeo-geometry/tools/spatialbench_generalization/NOTICE.

select
   DATE_TRUNC('month', tr.t_pickuptime) AS m, COUNT(tr.t_tripkey) AS n,
   AVG(tr.t_distance) AS avg_distance, AVG(tr.t_dropofftime - tr.t_pickuptime) AS avg_duration,
   AVG(tr.t_fare) AS avg_fare
FROM trip tr
WHERE ST_DWithin(
             ST_GeomFromWKB(tr.t_pickuploc),
             ST_GeomFromText('POLYGON((-111.9060 34.7347, -111.6160 34.7347, -111.6160 35.0047, -111.9060 35.0047, -111.9060 34.7347))'),
             0.045
     )
group by m
order by m
