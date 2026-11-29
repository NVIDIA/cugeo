SELECT id, CASE WHEN b IS NULL OR b = 0 THEN NULL ELSE a / b END, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa
