SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.id > qb.id AND qa.a / qa.b = qb.d
