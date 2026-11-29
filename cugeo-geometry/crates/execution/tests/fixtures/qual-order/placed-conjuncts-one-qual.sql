SELECT qa.id, x.id, y.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb x ON qa.k = x.k AND qa.a / qa.b > 0 JOIN qb y ON qa.k + 1 = y.k WHERE qa.b <> 0
