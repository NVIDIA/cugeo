SELECT p.id, q.id FROM points p LEFT JOIN (SELECT id, d FROM points ORDER BY id LIMIT 1) q ON p.id = q.id AND ST_AsText(ST_GeomFromWKB(p.geom), q.d) <> 'POINT EMPTY'
