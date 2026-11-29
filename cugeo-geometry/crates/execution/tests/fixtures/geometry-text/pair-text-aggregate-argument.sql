SELECT min(p.id), max(ST_AsText(ST_GeomFromWKB(p.geom), q.d)) FROM points p JOIN (SELECT id, d FROM points ORDER BY id LIMIT 1) q ON p.id = q.id
