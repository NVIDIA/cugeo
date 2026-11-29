SELECT x.id, ST_Area(ST_Buffer(ST_GeomFromWKB(x.a), y.w)) AS a FROM legs x LEFT JOIN (SELECT id, 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y ON x.id = y.id
