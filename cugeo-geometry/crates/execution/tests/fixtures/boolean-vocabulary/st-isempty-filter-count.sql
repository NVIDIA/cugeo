SELECT count(*) AS n, count(geom) AS g FROM vals WHERE ST_IsEmpty(ST_GeomFromWKB(geom))
