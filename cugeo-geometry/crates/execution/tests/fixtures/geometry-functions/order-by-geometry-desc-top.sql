SELECT id, ST_NPoints(ST_GeomFromWKB(geom)) AS n FROM flat ORDER BY ST_GeomFromWKB(geom) DESC NULLS FIRST, id LIMIT 12
