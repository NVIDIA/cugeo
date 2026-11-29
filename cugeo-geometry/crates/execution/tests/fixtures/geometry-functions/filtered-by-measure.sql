SELECT id FROM shapes WHERE ST_NPoints(ST_GeomFromWKB(geom)) >= 4 AND ST_XMin(ST_GeomFromWKB(geom)) >= 0
