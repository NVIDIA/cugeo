SELECT x.id, ST_Area(ST_Buffer(ST_GeomFromWKB(x.a), y.w)) AS a FROM legs x JOIN (SELECT MIN(id) AS id, 0.5::float8 AS w FROM legs) y ON x.id = y.id
