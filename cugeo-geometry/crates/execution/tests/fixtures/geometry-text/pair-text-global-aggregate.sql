SELECT p.id, ST_AsText(ST_GeomFromWKB(p.geom), q.d) FROM points p JOIN (SELECT max(id) AS id, min(d) AS d FROM points) q ON p.id = q.id
