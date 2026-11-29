SELECT id, ST_AsEWKB(ST_GeomFromWKB(geom)) AS e FROM shapes WHERE ST_AsBinary(ST_GeomFromWKB(geom)) IS NOT NULL AND id % 2 = 0
