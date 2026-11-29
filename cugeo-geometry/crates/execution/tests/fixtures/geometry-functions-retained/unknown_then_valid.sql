SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8 quad_segs=8')) AS ewkt FROM retained WHERE i=1 ORDER BY i
