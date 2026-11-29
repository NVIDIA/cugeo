SELECT ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromWKB(a))) / 1000 AS r FROM legs ORDER BY id LIMIT 1
