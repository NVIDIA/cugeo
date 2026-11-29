-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

CREATE TEMP VIEW hcc_wrong_join AS
SELECT c.reporting_region, count(c.parcel_id) AS parcel_count,
       sum(ST_Area(c.geom)) AS impacted_area, ST_Union(c.geom) AS geom
FROM hcc_corridor_parcels c
JOIN habitat h ON ST_Intersects(c.geom, ST_GeomFromWKB(h.geometry, 0))
JOIN protected_areas z ON ST_Intersects(c.geom, ST_GeomFromWKB(z.geometry, 0))
GROUP BY c.reporting_region;

-- wrong_area sums each impacted parcel's administrative area instead of its corridor area.
CREATE TEMP VIEW hcc_wrong_area AS
SELECT i.reporting_region, count(i.parcel_id) AS parcel_count,
       sum(ST_Area(a.geom)) AS impacted_area, ST_Union(i.geom) AS geom
FROM hcc_impacted i JOIN hcc_admin_parcels a USING (parcel_id)
GROUP BY i.reporting_region;

-- wrong_ungrouped dissolves every impacted parcel into one row instead of one per reporting region.
CREATE TEMP VIEW hcc_wrong_ungrouped AS
SELECT min(reporting_region) AS reporting_region, count(parcel_id) AS parcel_count,
       sum(impacted_area) AS impacted_area, ST_Union(geom) AS geom
FROM hcc_impacted HAVING count(*) > 0;
