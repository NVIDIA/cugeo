SELECT id, ST_IsEmpty(ST_GeomFromWKB(geom)) AS e FROM geoms
