SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=unknown') FROM shapes s WHERE s.id IN (13, 14)
