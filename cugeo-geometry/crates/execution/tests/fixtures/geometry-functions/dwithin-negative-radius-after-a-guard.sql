SELECT count(*) AS c FROM plain WHERE id = 15 AND ST_DWithin(ST_GeomFromWKB(geom), ST_GeomFromText('POINT (2 1)'), -1.0)
