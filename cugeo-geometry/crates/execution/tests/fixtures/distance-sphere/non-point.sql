SELECT id, ST_DistanceSphere(ST_GeomFromWKB(g, 4326), ST_GeomFromWKB(g, 4326), 1.0) AS d FROM shapes ORDER BY id
