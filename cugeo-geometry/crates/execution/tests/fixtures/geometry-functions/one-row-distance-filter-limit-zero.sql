SELECT COUNT(*) AS n FROM (SELECT ST_GeomFromWKB(a) AS a, ST_GeomFromWKB(b) AS b FROM legs ORDER BY id LIMIT 0) s WHERE ST_Distance(a, b) < 1 OR ST_Length(ST_MakeLine(a, b)) > 1
