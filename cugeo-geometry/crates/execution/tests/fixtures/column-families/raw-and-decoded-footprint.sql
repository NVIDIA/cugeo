SELECT p.ride_id AS origin_ride, p.footprint, q.ride_id
FROM rides p JOIN rides q
  ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint))
ORDER BY p.ride_id, q.ride_id
