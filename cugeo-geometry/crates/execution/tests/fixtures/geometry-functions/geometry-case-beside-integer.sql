SELECT id, CASE WHEN w > 0 THEN ST_Centroid(ST_GeomFromWKB(geom)) ELSE 1 END AS c FROM shapes
