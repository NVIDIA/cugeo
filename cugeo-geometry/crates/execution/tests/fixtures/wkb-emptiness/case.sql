SELECT id, CASE WHEN ST_IsEmpty(ST_GeomFromWKB(geom)) THEN 'empty' WHEN geom IS NULL THEN 'null' ELSE 'shape' END AS k FROM geoms
