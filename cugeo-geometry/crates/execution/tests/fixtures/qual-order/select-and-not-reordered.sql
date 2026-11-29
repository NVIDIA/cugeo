SELECT id, (a / b > 0 AND b <> 0), ST_X(ST_GeomFromWKB(qa.geom)) FROM qa
