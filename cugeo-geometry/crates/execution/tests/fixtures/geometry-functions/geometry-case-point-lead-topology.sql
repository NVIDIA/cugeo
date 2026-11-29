SELECT id, ST_Intersects(CASE WHEN w > 1 THEN ST_Centroid(ST_GeomFromWKB(geom)) ELSE ST_GeomFromWKB(geom) END, ST_GeomFromText('POLYGON ((0 0, 6 0, 6 6, 0 6, 0 0))')) AS i FROM knots ORDER BY id
