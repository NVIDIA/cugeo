SELECT id FROM lines ORDER BY ST_GeomFromWKB(geom) DESC, id LIMIT 5
