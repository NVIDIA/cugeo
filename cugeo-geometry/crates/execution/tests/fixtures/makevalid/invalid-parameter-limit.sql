SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=unknown') FROM shapes s WHERE s.id >= 15 ORDER BY s.id LIMIT 1
