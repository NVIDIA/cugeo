SELECT id, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) AS a, ST_NPoints(ST_Buffer(ST_GeomFromWKB(geom), 0.5)) AS n, ST_Area(ST_Buffer(ST_GeomFromWKB(geom), -0.25)) AS eroded FROM shapes
