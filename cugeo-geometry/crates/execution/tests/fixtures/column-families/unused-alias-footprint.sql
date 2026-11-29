SELECT x.rid, q.ride_id
FROM (SELECT ride_id AS rid, footprint AS fp, origin FROM rides) x
JOIN rides q ON ST_Within(ST_GeomFromWKB(x.origin), ST_GeomFromWKB(q.footprint))
ORDER BY x.rid, q.ride_id
