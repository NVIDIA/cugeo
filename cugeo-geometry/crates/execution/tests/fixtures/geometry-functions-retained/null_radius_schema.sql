SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),NULL::float8,'unknown=8') AS result_type, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),NULL::float8,'unknown=8')) AS ewkt FROM retained WHERE i=1 ORDER BY i
