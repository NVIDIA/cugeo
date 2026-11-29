SELECT id, CASE WHEN id > 0 THEN id::float8 ELSE 1::float8 / 0::float8 END AS v, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
