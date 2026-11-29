SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,'quad_segs=8') AS ewkb FROM retained ORDER BY i
