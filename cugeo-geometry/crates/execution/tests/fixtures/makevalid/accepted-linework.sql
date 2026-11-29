SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'method=linework') FROM shapes s
