SELECT id, NOT ST_IsEmpty(ST_GeomFromWKB(geom)) AS ne, ST_IsEmpty(ST_GeomFromWKB(geom)) IS NULL AS n, geom IS NULL AS g FROM geoms
