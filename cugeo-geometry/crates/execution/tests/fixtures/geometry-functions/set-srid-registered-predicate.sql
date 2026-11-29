SELECT id FROM labeled WHERE ST_DWithin(ST_GeomFromWKB(g), ST_SetSRID(ST_GeomFromText('POLYGON((0 0, 5 0, 5 5, 0 5, 0 0))'), 4326), 1)
