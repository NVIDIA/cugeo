WITH r AS (
  SELECT ride_id,
         ST_Distance(ST_GeomFromWKB(origin), ST_GeomFromWKB(dest)) AS len,
         footprint
  FROM rides)
SELECT r.ride_id, MAX(r.len) AS len, COUNT(*) AS stations_inside
FROM stations s JOIN r
  ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint))
GROUP BY r.ride_id
ORDER BY r.ride_id
