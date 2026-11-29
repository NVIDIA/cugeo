SELECT i AS id, (i<>1 OR ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') IS NOT NULL) AS value FROM retained ORDER BY i
