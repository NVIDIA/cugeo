SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa LEFT JOIN qb ON qa.k = qb.k AND qa.a / (qb.d - qa.c) > 0 WHERE qa.id = 2 AND qb.id IS NULL
