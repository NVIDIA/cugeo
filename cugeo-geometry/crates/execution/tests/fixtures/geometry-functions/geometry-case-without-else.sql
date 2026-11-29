SELECT id, w, CASE WHEN w > 1 THEN ST_GeomFromWKB(geom) END AS g FROM flat
