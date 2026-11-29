SELECT id FROM flat ORDER BY ST_SetSRID(ST_GeomFromWKB(geom), 4326), id
