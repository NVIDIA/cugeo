SELECT qa.id, qb.id FROM qa JOIN qb ON ST_DWithin(ST_GeomFromWKB(qa.geom), ST_GeomFromWKB(qb.geom), 0.25) AND qa.a / (qb.d - qa.c) >= 0 AND qb.d <> qa.c
