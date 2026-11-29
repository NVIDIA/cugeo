SELECT id, CASE WHEN id > 0 THEN 1::float8 ELSE 1e-300::float8 / 1e300::float8 END AS v, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
