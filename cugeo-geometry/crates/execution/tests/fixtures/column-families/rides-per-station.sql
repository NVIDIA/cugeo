SELECT s.station_id, COUNT(*) AS n
FROM stations s JOIN rides r
  ON ST_Intersects(ST_GeomFromWKB(r.footprint), ST_GeomFromWKB(s.location))
WHERE ST_X(ST_GeomFromWKB(r.origin)) > 3
GROUP BY s.station_id
ORDER BY s.station_id
