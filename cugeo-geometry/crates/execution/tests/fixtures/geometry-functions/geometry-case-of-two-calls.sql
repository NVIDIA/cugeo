SELECT id, CASE WHEN w > 0.5 THEN ST_Envelope(ST_GeomFromWKB(geom)) ELSE ST_Centroid(ST_GeomFromWKB(geom)) END AS g FROM flat ORDER BY id
