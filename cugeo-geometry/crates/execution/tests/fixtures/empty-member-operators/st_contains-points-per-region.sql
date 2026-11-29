SELECT a.id AS a, COUNT(*) AS c FROM targets t JOIN mpoly a ON ST_Contains(ST_GeomFromWKB(a.geometry), ST_GeomFromWKB(t.geometry)) GROUP BY a.id
