SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,'quad_segs=bad quad_segs=8') AS ewkb FROM retained WHERE i=1 ORDER BY i
