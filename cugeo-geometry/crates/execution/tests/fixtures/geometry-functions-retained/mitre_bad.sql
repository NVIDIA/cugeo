SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g),1,'mitre_limit=garbage') AS ewkb FROM retained WHERE i=1 ORDER BY i
