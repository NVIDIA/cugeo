SELECT a.id AS a, b.id AS b, ST_DWithin(ST_GeomFromWKB(b.geom), ST_GeomFromWKB(a.geom), -2.0) AS w FROM plain a JOIN knots b ON a.id % 5 = b.id
