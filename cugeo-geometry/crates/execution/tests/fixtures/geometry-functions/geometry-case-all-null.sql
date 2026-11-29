SELECT id, CASE WHEN w > 0 THEN NULL::geometry END AS a, CASE WHEN id > 100 THEN ST_Centroid(ST_GeomFromWKB(geom)) ELSE NULL END AS b FROM flat ORDER BY id
