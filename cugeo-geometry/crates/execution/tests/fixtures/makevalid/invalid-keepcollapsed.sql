SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g), 'keepcollapsed=maybe') FROM shapes s
