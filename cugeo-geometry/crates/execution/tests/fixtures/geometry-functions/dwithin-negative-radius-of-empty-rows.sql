SELECT id, ST_DWithin(ST_GeomFromText('POINT (2 1)'), ST_GeomFromWKB(geom), -0.5) AS w FROM plain WHERE ST_NPoints(ST_GeomFromWKB(geom)) = 0
