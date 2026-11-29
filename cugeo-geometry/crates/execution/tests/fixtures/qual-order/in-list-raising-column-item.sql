SELECT id, ST_X(ST_GeomFromWKB(qa.geom)), a IN (0, c / b), a NOT IN (0, c / b) FROM qa WHERE b <> 0 OR a = 0
