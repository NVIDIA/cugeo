SELECT id FROM flat WHERE ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_GeomFromText('POINT(1 2)'), 1)
