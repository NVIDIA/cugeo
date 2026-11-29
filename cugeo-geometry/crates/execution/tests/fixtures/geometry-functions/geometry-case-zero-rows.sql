SELECT id, CASE WHEN w > 0 THEN ST_Centroid(ST_GeomFromWKB(geom)) ELSE ST_GeomFromWKB(geom) END AS g FROM flat WHERE id > 100
