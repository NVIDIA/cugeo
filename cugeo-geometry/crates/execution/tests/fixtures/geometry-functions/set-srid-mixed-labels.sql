SELECT id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_SetSRID(ST_GeomFromText('POINT(0 0)'), 3857), 1) AS d FROM flat
