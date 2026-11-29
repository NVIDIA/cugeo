SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'Method=Structure') FROM shapes s
