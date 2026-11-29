-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
-- SPDX-License-Identifier: Apache-2.0

WITH address_zones AS (
  SELECT a.address_id, z.location_id
  FROM addresses a JOIN zones z ON
    ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(a.geometry, 4326))
), pickup_zones AS (
  SELECT t.trip_id, z.location_id
  FROM trips t JOIN zones z ON z.zone_ordinal < 120 AND
    ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(t.geometry, 4326))
), candidates AS (
  SELECT p.trip_id, a.address_id,
         ST_DistanceSphere(ST_GeomFromWKB(t.geometry, 4326), ST_GeomFromWKB(d.geometry, 4326),
                           6371000.0) / 1000.0 AS distance_km
  FROM pickup_zones p
  JOIN address_zones a ON a.location_id = p.location_id
  JOIN trips t ON t.trip_id = p.trip_id
  JOIN addresses d ON d.address_id = a.address_id
  WHERE p.location_id = :zone
), ranked AS (
  SELECT trip_id, address_id, distance_km,
         ROW_NUMBER() OVER (PARTITION BY trip_id ORDER BY distance_km, address_id) AS nearest_rank
  FROM candidates
)
SELECT t.trip_id, t.pickup_datetime, t.passenger_count, t.fare_amount,
       replace(d.add_number::text || ' ' || COALESCE(d.stn_predir, '') || ' ' || d.street_name || ' ' ||
               COALESCE(d.stn_postyp, ''), '  ', ' ') AS pickup_address,
       r.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM ranked r
JOIN trips t ON t.trip_id = r.trip_id
JOIN addresses d ON d.address_id = r.address_id
WHERE r.nearest_rank = 1;
