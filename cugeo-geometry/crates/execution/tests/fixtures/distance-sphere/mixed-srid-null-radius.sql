SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a, 4326), ST_GeomFromWKB(b, 3857), r) AS d FROM pairs WHERE r IS NULL ORDER BY id
