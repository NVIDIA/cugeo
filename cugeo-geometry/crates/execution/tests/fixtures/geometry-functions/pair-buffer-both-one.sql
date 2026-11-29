SELECT x.id, ST_Area(ST_Buffer(ST_GeomFromWKB(x.a), y.w)) AS a FROM (SELECT id, a FROM legs ORDER BY id LIMIT 1) x JOIN (SELECT id, 0.5::float8 AS w FROM legs ORDER BY id LIMIT 1) y ON x.id = y.id
