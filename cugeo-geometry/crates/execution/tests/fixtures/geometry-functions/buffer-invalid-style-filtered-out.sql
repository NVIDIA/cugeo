SELECT id, ST_Buffer(ST_GeomFromWKB(geom), 0.5, 'unknown=8') AS g FROM shapes WHERE id < 0
