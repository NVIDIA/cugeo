SELECT i AS id, ST_AsEWKT(CASE WHEN i=1 THEN ST_Buffer(ST_GeomFromWKB(g),1,'unknown=8') ELSE ST_GeomFromWKB(g) END) AS ewkt FROM retained ORDER BY i
