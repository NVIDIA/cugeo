SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'METHOD=bogus method=linework') FROM shapes s
