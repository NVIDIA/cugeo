SELECT r.ride_id, ST_Distance(ST_GeomFromWKB(r.origin), ST_GeomFromWKB(r.dest)) AS len
FROM rides r
WHERE ST_Within(ST_GeomFromWKB(r.origin),
                (SELECT ST_GeomFromWKB(f.footprint) FROM rides f WHERE f.ride_id = 1 LIMIT 1))
ORDER BY len DESC, r.ride_id ASC
LIMIT 5
