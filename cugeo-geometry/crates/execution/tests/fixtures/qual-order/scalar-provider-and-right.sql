SELECT qa.id, (qa.b <> 0 AND (SELECT sum(1 / d) FROM qb) > 0) AS p, qa.t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE qa.id = 2
