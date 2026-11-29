SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.a / qa.b = qb.d AND qa.id > qb.id
