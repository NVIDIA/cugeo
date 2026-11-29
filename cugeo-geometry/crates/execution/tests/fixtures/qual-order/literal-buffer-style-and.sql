SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) FROM qa WHERE ST_IsEmpty(ST_Buffer(ST_MakePoint(0, 0), 1, 'unknown=8')) AND id < 0 ORDER BY id
