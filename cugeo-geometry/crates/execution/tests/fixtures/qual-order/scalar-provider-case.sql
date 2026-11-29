SELECT qa.id, CASE WHEN qa.b = 0 THEN qa.a::bigint ELSE (SELECT sum(1 / d) FROM qb) END AS v, qa.t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE qa.id = 2
