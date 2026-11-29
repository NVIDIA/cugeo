SELECT id, ST_X(ST_GeomFromWKB(qa.geom)), a IN (b, c, 1), a NOT IN (b, c), t IN (t2, 'q'), f IN (g, h, 1.0), k IN (a + 1, c) FROM qa
