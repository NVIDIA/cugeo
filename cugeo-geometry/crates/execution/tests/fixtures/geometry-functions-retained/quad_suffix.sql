SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,'quad_segs=8junk') AS ewkb FROM retained WHERE i=1 ORDER BY i
