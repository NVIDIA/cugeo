SELECT id, ST_IsEmpty(CASE WHEN w > 0 THEN ST_Centroid(ST_GeomFromWKB(geom)) END) AS e FROM shapes ORDER BY id
