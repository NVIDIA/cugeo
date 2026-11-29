SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.k = qb.k AND qb.d IN (qa.a, qa.b, qa.c + 1)
