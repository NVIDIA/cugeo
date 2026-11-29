SELECT id, ST_AsBinary(ST_GeomFromWKB(geom)) AS b, ST_SRID(ST_GeomFromWKB(geom)) AS s FROM shapes WHERE id < 0
