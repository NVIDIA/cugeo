SELECT id, CASE WHEN w > 0.2 THEN ST_Envelope(ST_GeomFromWKB(geom)) ELSE ST_Centroid(ST_GeomFromWKB(geom)) END AS g FROM flat WHERE id <> 5 ORDER BY id DESC LIMIT 7
