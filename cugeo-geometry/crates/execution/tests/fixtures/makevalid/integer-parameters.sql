SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 1) FROM shapes s
