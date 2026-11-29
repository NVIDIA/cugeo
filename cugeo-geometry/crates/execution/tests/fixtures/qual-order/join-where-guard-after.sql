SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.k = qb.k WHERE qa.f / (qb.d - qa.c) > 0 AND qb.d <> qa.c
