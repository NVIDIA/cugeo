SELECT id, ST_SetSRID(ST_GeomFromWKB(geom), 4326) AS g FROM shapes ORDER BY id
