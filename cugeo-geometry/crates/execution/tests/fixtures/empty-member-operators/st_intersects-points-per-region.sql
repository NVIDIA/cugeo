SELECT a.id AS a, COUNT(*) AS c FROM targets t JOIN mpoly a ON ST_Intersects(ST_GeomFromWKB(t.geometry), ST_GeomFromWKB(a.geometry)) GROUP BY a.id
