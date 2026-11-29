SELECT id, ST_X(ST_GeomFromWKB(qa.geom)), tsm IN (tsu, TIMESTAMP '1970-01-01 00:00:00'), tsu IN (tsm, TIMESTAMP '2024-01-01 00:00:00.0015') FROM qa
