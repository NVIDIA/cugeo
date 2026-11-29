SELECT ride_id, ST_Distance(ST_GeomFromWKB(origin), ST_GeomFromWKB(dest)) AS len
FROM rides
WHERE ST_Intersects(ST_GeomFromWKB(footprint), ST_GeomFromText('POLYGON ((0 0, 30 0, 30 30, 0 30, 0 0))'))
  AND ST_Within(ST_GeomFromWKB(origin), ST_GeomFromText('POLYGON ((0 0, 30 0, 30 30, 0 30, 0 0))'))
ORDER BY len DESC, ride_id
LIMIT 5
