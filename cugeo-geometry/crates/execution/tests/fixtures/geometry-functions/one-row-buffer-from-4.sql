SELECT ST_Area(ST_Buffer(a, w)) AS r FROM (SELECT ST_GeomFromWKB(a) AS a, w FROM legs WHERE id >= 4 ORDER BY id LIMIT 1) s
