SELECT id, ST_NPoints(ST_GeomFromWKB(geom)) FROM rejects WHERE id IN (6, 10)
