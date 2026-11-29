SELECT id, CASE WHEN w > 1 THEN ST_GeomFromWKB(geom) ELSE ST_Centroid(ST_GeomFromWKB(geom)) END AS g FROM flat ORDER BY g, id
