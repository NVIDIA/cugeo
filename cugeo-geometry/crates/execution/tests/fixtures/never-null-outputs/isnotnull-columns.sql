SELECT id, label IS NOT NULL AS l, x IS NULL AS x, geom IS NULL AS g, ST_GeomFromWKB(geom) IS NOT NULL AS d FROM pts
