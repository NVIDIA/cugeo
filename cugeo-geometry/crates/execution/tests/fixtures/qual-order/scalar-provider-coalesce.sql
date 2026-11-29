SELECT qa.id, COALESCE(qa.a::bigint, (SELECT sum(1 / d) FROM qb)) AS v, qa.t, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE qa.id = 2
