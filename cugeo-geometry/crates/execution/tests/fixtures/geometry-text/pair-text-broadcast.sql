SELECT p.id, ST_AsText(ST_GeomFromWKB(p.geom), q.d) FROM points p CROSS JOIN (SELECT min(d) AS d FROM points) q
