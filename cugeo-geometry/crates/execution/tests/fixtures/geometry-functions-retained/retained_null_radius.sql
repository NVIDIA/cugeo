SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),NULL::float8,'quad_segs=8') AS ewkb FROM retained WHERE i=1 ORDER BY i
