SELECT id, CASE WHEN w > 0 THEN ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) END AS a FROM knots ORDER BY id
