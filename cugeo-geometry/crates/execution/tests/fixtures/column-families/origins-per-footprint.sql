SELECT q.ride_id, COUNT(*) AS n
FROM rides p JOIN rides q
  ON ST_Within(ST_GeomFromWKB(p.origin), ST_GeomFromWKB(q.footprint))
GROUP BY q.ride_id
ORDER BY q.ride_id
