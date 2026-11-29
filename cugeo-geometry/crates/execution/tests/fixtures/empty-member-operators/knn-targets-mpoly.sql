SELECT t.id AS t, ST_Distance(ST_GeomFromWKB(t.geometry), ST_GeomFromWKB(a.geometry)) AS d FROM targets t JOIN mpoly a ON ST_KNN(ST_GeomFromWKB(t.geometry), ST_GeomFromWKB(a.geometry), 2, FALSE)
