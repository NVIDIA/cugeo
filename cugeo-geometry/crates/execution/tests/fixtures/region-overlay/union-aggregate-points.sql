SELECT ST_Union(ST_GeomFromWKB(p.g)) AS g FROM pts p
