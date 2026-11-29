SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a, 4326), ST_GeomFromWKB(b)) AS d FROM pairs WHERE id < 90 ORDER BY id
