SELECT qa.id, qb.id, qa.t, qb.d, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.k = qb.k ORDER BY qa.id, qb.id
