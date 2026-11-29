SELECT id, ST_Length(ST_GeomFromWKB(geom)) AS l, ST_Length(ST_GeomFromWKB(geom)) / 1000 AS km FROM shapes ORDER BY id
