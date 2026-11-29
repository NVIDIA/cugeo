SELECT id, ST_DWithin(ST_SetSRID(ST_GeomFromWKB(geom), 4326), ST_SetSRID(ST_GeomFromWKB(geom), 4326), 1) AS d FROM flat
