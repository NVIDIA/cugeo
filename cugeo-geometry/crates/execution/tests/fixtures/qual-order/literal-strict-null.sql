SELECT id, NULL::int4 / (1 / 0) AS v, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
