SELECT p.ride_id, q.ride_id AS region_ride
FROM rides p JOIN rides q
  ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint))
WHERE p.footprint IS NULL
ORDER BY p.ride_id, q.ride_id
