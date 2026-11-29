SELECT id, g FROM (SELECT id, ST_GeomFromWKB(geom) AS g FROM nonnullable) s WHERE id <> 2
