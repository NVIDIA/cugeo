SELECT qa.id, ((SELECT sum(1 / d) FROM qb) > 0 AND qa.id < 0) AS p, qa.t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa
