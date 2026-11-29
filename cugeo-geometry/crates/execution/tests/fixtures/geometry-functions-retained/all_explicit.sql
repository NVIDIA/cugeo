SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1.0::float8,'quad_segs=8 endcap=round join=round side=both') AS ewkb FROM retained WHERE i=1 ORDER BY i
