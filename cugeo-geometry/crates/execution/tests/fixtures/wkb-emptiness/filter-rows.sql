SELECT id FROM geoms WHERE NOT ST_IsEmpty(ST_GeomFromWKB(geom)) AND id > 3
