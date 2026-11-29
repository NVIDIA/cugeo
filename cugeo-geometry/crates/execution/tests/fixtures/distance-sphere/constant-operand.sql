SELECT id, ST_DistanceSphere(ST_GeomFromWKB(a), ST_GeomFromText('POINT(-73.98 40.75)'), 6371000.0) AS d FROM pairs ORDER BY id
