-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH selected AS (
  SELECT z.zcta5ce10, z.intptlon10, z.intptlat10, s.stusps, z.geometry
  FROM zips z JOIN states s ON
    ST_Contains(ST_GeomFromWKB(s.geometry, 4326),
                ST_SetSRID(ST_MakePoint(z.intptlon10, z.intptlat10), 4326))
  WHERE s.stusps = :'state'
), memberships AS (
  SELECT t.stop_id, z.zcta5ce10
  FROM stops t JOIN selected z ON
    ST_Within(ST_GeomFromWKB(t.geometry, 4326), ST_GeomFromWKB(z.geometry, 4326))
), grouped AS (
  SELECT zcta5ce10, COUNT(*) AS stop_count FROM memberships GROUP BY zcta5ce10
)
SELECT z.zcta5ce10, z.intptlon10, z.intptlat10, z.stusps, z.geometry,
       COALESCE(g.stop_count, 0::bigint) AS stop_count
FROM selected z LEFT JOIN grouped g ON z.zcta5ce10 = g.zcta5ce10;
