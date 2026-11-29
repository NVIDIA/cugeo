SELECT qa.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE qa.id = 2 AND NOT EXISTS (SELECT 1 FROM qb WHERE qa.k = qb.k AND qa.a / (qa.c - qb.d) > 0)
