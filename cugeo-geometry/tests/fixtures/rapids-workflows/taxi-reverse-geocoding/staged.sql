CREATE TEMP VIEW taxi_address_zones AS
SELECT a.address_id, z.location_id, ST_GeomFromWKB(a.geometry, 4326) AS geom
FROM addresses a JOIN zones z ON
  ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(a.geometry, 4326));
CREATE TEMP VIEW taxi_pickup_zones AS
SELECT t.trip_id, z.location_id, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM trips t JOIN zones z ON z.zone_ordinal < 120 AND
  ST_Contains(ST_GeomFromWKB(z.geometry, 4326), ST_GeomFromWKB(t.geometry, 4326));
CREATE TEMP VIEW taxi_zone_counts AS
SELECT z.location_id, z.zone_ordinal,
       COALESCE(a.address_count, 0::bigint) AS address_count,
       CASE WHEN z.zone_ordinal < 120 THEN COALESCE(p.pickup_count, 0::bigint) END AS pickup_count,
       ST_GeomFromWKB(z.geometry, 4326) AS geom
FROM zones z
LEFT JOIN (SELECT location_id, COUNT(*) AS address_count FROM taxi_address_zones
           GROUP BY location_id) a ON a.location_id = z.location_id
LEFT JOIN (SELECT location_id, COUNT(*) AS pickup_count FROM taxi_pickup_zones
           GROUP BY location_id) p ON p.location_id = z.location_id;
CREATE TEMP VIEW taxi_candidates AS
SELECT p.trip_id, a.address_id,
       ST_DistanceSphere(ST_GeomFromWKB(t.geometry, 4326), ST_GeomFromWKB(d.geometry, 4326),
                         6371000.0) / 1000.0 AS distance_km,
       ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM taxi_pickup_zones p
JOIN taxi_address_zones a ON a.location_id = p.location_id
JOIN trips t ON t.trip_id = p.trip_id
JOIN addresses d ON d.address_id = a.address_id
WHERE p.location_id = :zone;
CREATE TEMP VIEW taxi_nearest_address AS
SELECT r.trip_id, r.address_id, r.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM (SELECT trip_id, address_id, distance_km,
             ROW_NUMBER() OVER (PARTITION BY trip_id ORDER BY distance_km, address_id) AS nearest_rank
      FROM taxi_candidates) r
JOIN trips t ON t.trip_id = r.trip_id
WHERE r.nearest_rank = 1;
CREATE TEMP VIEW taxi_nearest_pickup AS
SELECT r.address_id, r.trip_id, r.distance_km, ST_GeomFromWKB(d.geometry, 4326) AS geom
FROM (SELECT address_id, trip_id, distance_km,
             ROW_NUMBER() OVER (PARTITION BY address_id ORDER BY distance_km, trip_id) AS nearest_rank
      FROM taxi_candidates) r
JOIN addresses d ON d.address_id = r.address_id
WHERE r.nearest_rank = 1;
CREATE TEMP VIEW taxi_final AS
SELECT t.trip_id, t.pickup_datetime, t.passenger_count, t.fare_amount,
       replace(d.add_number::text || ' ' || COALESCE(d.stn_predir, '') || ' ' || d.street_name || ' ' ||
               COALESCE(d.stn_postyp, ''), '  ', ' ') AS pickup_address,
       n.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM taxi_nearest_address n
JOIN trips t ON t.trip_id = n.trip_id
JOIN addresses d ON d.address_id = n.address_id;
