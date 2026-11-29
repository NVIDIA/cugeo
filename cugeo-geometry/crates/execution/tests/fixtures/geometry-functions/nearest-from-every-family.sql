SELECT a.id, ST_Distance(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom)) AS d FROM plain a JOIN knots b ON ST_KNN(ST_GeomFromWKB(a.geom), ST_GeomFromWKB(b.geom), 2, FALSE)
