SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1.0::float8,'unknown=8') AS ewkb FROM retained WHERE i=1 ORDER BY i
