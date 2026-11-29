SELECT r.ride_id, COUNT(*) AS n
FROM stations s JOIN rides r
  ON ST_Within(ST_GeomFromWKB(s.location), ST_GeomFromWKB(r.footprint))
WHERE ST_Intersects(ST_GeomFromWKB(r.origin), ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))'))
GROUP BY r.ride_id
ORDER BY r.ride_id
