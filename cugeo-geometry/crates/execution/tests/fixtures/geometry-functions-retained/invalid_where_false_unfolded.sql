SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8')) AS ewkt FROM retained WHERE i=0 ORDER BY i
