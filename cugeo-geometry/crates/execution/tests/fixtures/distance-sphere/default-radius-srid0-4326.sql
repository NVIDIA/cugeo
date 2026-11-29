SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a), ST_GeomFromWKB(b, 4326)) AS d FROM pairs WHERE id < 90 ORDER BY id
