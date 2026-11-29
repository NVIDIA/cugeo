SELECT id FROM labeled WHERE ST_DWithin(ST_GeomFromWKB(g), ST_GeomFromText('POINT(1 2)'), 1)
