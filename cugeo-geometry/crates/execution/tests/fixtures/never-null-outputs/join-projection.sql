SELECT p.id, z.key, p.label IS NULL AS l, p.id > z.key AS c, z.geom IS NULL AS g FROM pts p JOIN zns z ON ST_Within(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom))
