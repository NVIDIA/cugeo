SELECT COUNT(*) AS n FROM (SELECT ST_GeomFromWKB(a) AS a, ST_GeomFromWKB(b) AS b FROM legs ORDER BY id LIMIT 1) s WHERE ST_DWithin(a, b, 5.0)
