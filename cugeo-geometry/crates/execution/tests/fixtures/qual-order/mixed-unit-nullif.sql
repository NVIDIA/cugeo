SELECT id, ST_X(ST_GeomFromWKB(qa.geom)), NULLIF(tsm, tsu), NULLIF(tsu, tsm) FROM qa
