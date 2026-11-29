SELECT qa.id, ((SELECT sum(1 / d) FROM qb) > 0 AND qa.b <> 0) AS p, qa.t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE qa.id = 3
