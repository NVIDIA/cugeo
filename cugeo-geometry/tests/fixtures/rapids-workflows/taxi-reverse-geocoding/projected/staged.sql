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
CREATE TEMP VIEW taxi_projected_addresses AS
SELECT a.address_id, a.location_id, ST_Transform(ST_GeomFromWKB(d.geometry, 4326), 32618) AS geom
FROM taxi_address_zones a JOIN addresses d ON d.address_id = a.address_id;
CREATE TEMP VIEW taxi_projected_pickups AS
SELECT p.trip_id, p.location_id, ST_Transform(ST_GeomFromWKB(t.geometry, 4326), 32618) AS geom
FROM taxi_pickup_zones p JOIN trips t ON t.trip_id = p.trip_id;
CREATE TEMP VIEW taxi_nearest_address AS
SELECT r.trip_id, r.address_id, r.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM (SELECT p.trip_id, n.address_id, ST_Distance(p.geom, n.geom) / 1000.0 AS distance_km
      FROM taxi_projected_pickups p CROSS JOIN LATERAL (
        SELECT a.address_id, a.geom FROM taxi_projected_addresses a WHERE a.location_id = :zone
        ORDER BY p.geom <-> a.geom LIMIT 1) n
      WHERE p.location_id = :zone) r
JOIN trips t ON t.trip_id = r.trip_id;
CREATE TEMP VIEW taxi_nearest_pickup AS
SELECT r.address_id, r.trip_id, r.distance_km, ST_GeomFromWKB(d.geometry, 4326) AS geom
FROM (SELECT a.address_id, n.trip_id, ST_Distance(a.geom, n.geom) / 1000.0 AS distance_km
      FROM taxi_projected_addresses a CROSS JOIN LATERAL (
        SELECT p.trip_id, p.geom FROM taxi_projected_pickups p WHERE p.location_id = :zone
        ORDER BY a.geom <-> p.geom LIMIT 1) n
      WHERE a.location_id = :zone) r
JOIN addresses d ON d.address_id = r.address_id;
CREATE TEMP VIEW taxi_final AS
SELECT t.trip_id, t.pickup_datetime, t.passenger_count, t.fare_amount,
       replace(d.add_number::text || ' ' || COALESCE(d.stn_predir, '') || ' ' || d.street_name || ' ' ||
               COALESCE(d.stn_postyp, ''), '  ', ' ') AS pickup_address,
       n.distance_km, ST_GeomFromWKB(t.geometry, 4326) AS geom
FROM taxi_nearest_address n
JOIN trips t ON t.trip_id = n.trip_id
JOIN addresses d ON d.address_id = n.address_id;
