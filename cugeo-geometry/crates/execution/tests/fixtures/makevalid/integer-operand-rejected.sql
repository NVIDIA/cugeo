SELECT s.id, ST_MakeValid(s.k, 'method=unknown') FROM shapes s
