SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'foo=bar') FROM shapes s
