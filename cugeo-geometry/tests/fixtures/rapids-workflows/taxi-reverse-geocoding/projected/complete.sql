-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH projected_addresses AS (
  SELECT a.address_id, z.location_id, ST_Transform(ST_GeomFromWKB(a.geometry, 4326), 32618) AS geom
  FROM addresses a JOIN zones z ON
    ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(a.geometry, 4326))
), projected_pickups AS (
  SELECT t.trip_id, z.location_id, ST_Transform(ST_GeomFromWKB(t.geometry, 4326), 32618) AS geom
  FROM trips t JOIN zones z ON z.zone_ordinal < 120 AND
    ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(t.geometry, 4326))
), nearest AS (
  SELECT p.trip_id, n.address_id, ST_Distance(p.geom, n.geom) / 1000.0 AS distance_km
  FROM projected_pickups p CROSS JOIN LATERAL (
    SELECT a.address_id, a.geom FROM projected_addresses a WHERE a.location_id = :zone
    ORDER BY p.geom <-> a.geom LIMIT 1) n
  WHERE p.location_id = :zone
)
SELECT t.trip_id, t.pickup_datetime, t.passenger_count, t.fare_amount,
       replace(d.add_number::text || ' ' || COALESCE(d.stn_predir, '') || ' ' || d.street_name || ' ' ||
               COALESCE(d.stn_postyp, ''), '  ', ' ') AS pickup_address,
       r.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM nearest r
JOIN trips t ON t.trip_id = r.trip_id
JOIN addresses d ON d.address_id = r.address_id;
