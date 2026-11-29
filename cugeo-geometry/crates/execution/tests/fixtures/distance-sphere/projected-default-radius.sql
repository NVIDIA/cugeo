SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a, 3857), ST_GeomFromWKB(b, 3857)) AS d FROM pairs WHERE id < 90 ORDER BY id
