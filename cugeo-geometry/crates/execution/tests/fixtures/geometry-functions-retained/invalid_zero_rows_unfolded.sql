SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g,4326),1,'unknown=8')) AS ewkt FROM retained_none ORDER BY i
