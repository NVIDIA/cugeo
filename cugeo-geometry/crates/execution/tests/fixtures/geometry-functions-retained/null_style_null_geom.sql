SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1.0::float8,NULL::text) AS ewkb FROM retained WHERE i=3 ORDER BY i
