SELECT i AS id, (i=2 AND ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') IS NOT NULL) AS value FROM retained ORDER BY i
