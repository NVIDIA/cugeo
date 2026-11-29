SELECT id, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) AS a FROM knots
