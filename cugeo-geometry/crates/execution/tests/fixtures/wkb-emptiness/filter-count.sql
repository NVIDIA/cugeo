SELECT count(*) AS n, count(geom) AS g FROM geoms WHERE ST_IsEmpty(ST_GeomFromWKB(geom))
