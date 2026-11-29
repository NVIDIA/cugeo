SELECT qa.id, qb.id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa JOIN qb ON qa.tsm IS NOT DISTINCT FROM qb.tsu
