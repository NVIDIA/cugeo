SELECT id, ST_Length(ST_GeomFromWKB(geom)) / 1000 AS km FROM shapes WHERE ST_Length(ST_GeomFromWKB(geom)) >= 0 ORDER BY km DESC, id
