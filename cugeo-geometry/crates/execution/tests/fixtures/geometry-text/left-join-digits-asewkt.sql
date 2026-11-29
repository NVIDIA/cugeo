SELECT p.id, ST_AsEWKT(ST_GeomFromWKB(p.geom), q.d) FROM points p LEFT JOIN (SELECT id, 3 AS d FROM points WHERE id % 2 = 0) q ON p.id = q.id ORDER BY p.id LIMIT 10
