SELECT id FROM knots WHERE w > 0 AND ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) > 1
