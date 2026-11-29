SELECT a.id AS a, ST_Distance(ST_GeomFromWKB(a.geometry), ST_GeomFromWKB(t.geometry)) AS d FROM mpoint a JOIN targets t ON ST_KNN(ST_GeomFromWKB(a.geometry), ST_GeomFromWKB(t.geometry), 2, FALSE)
