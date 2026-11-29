-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

CREATE TEMP VIEW redevelopment_wrong_developable AS
SELECT c.parcel_id, ST_Difference(c.geom, e.geom) AS geom
FROM redevelopment_clipped c
CROSS JOIN redevelopment_exclusion_inputs e;

CREATE TEMP VIEW redevelopment_wrong_candidates AS
SELECT d.parcel_id, d.geom
FROM redevelopment_wrong_developable d
WHERE NOT ST_IsEmpty(d.geom)
  AND EXISTS (
    SELECT 1 FROM redevelopment_station_buffers t WHERE ST_Intersects(d.geom, t.geom)
  );

CREATE TEMP VIEW redevelopment_wrong_difference AS
SELECT z.zone_type::text AS zone_group,
       z.zone_type,
       ST_Union(ST_CollectionExtract(ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)), 3)) AS geom
FROM redevelopment_wrong_candidates c
JOIN zones z
  ON z.geometry IS NOT NULL AND ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0))
WHERE NOT ST_IsEmpty(ST_CollectionExtract(ST_Intersection(c.geom, ST_GeomFromWKB(z.geometry, 0)), 3))
GROUP BY z.zone_type;
