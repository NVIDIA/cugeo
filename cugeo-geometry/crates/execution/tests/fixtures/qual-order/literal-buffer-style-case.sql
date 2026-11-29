SELECT id, CASE WHEN id > 0 THEN true ELSE ST_IsEmpty(ST_Buffer(ST_MakePoint(0, 0), 1, 'unknown=8')) END AS p, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa ORDER BY id
