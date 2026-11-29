SELECT s.id, s.k, s.owner, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s
