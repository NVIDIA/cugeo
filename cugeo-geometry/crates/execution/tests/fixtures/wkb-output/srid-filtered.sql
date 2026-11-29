SELECT id, ST_SRID(ST_GeomFromWKB(geom)) AS s FROM shapes WHERE id % 2 = 1
