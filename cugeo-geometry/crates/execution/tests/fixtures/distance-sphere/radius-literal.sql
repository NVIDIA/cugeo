SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a, 4326), ST_GeomFromWKB(b, 4326), 6371000.0) AS d FROM pairs ORDER BY id
