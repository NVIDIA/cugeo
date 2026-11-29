SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,NULL::text) AS result_type, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,NULL::text)) AS ewkt FROM retained WHERE i=1 ORDER BY i
