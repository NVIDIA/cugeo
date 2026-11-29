SELECT p.id, q.id AS q_id FROM (SELECT id, 1 AS d FROM points WHERE id % 2 = 0) q RIGHT JOIN points p ON p.id = q.id AND ST_AsEWKT(ST_GeomFromWKB(p.geom), q.d) <> 'POINT(0.3 4.4)' ORDER BY p.id
