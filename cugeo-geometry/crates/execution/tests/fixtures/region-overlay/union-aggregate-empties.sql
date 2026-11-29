SELECT ST_Union(ST_GeomFromWKB(a.g)) AS g FROM ra a WHERE a.id IN (7, 8, 16)
