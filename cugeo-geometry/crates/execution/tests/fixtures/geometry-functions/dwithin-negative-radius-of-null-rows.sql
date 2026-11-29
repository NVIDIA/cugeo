SELECT id, ST_DWithin(ST_GeomFromWKB(geom), ST_GeomFromText('POINT (2 1)'), -1.0) AS w FROM plain WHERE id = 15
