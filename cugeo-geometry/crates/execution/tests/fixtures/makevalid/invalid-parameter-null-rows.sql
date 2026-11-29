SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=unknown') FROM shapes s WHERE s.g IS NULL
