SELECT p.id, ST_AsText(ST_GeomFromWKB(p.geom), q.d) FROM (SELECT id, d FROM points ORDER BY id LIMIT 1) q JOIN points p ON p.id = q.id
