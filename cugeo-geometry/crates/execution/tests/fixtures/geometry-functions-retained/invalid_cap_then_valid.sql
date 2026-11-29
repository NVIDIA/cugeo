SELECT i AS id, ST_AsEWKT(ST_Buffer(ST_GeomFromWKB(g),1,'endcap=wrong endcap=round')) AS ewkt FROM retained WHERE i=1 ORDER BY i
