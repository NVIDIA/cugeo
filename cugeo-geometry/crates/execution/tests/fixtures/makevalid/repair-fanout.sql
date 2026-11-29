SELECT s.id, t.id, ST_MakeValid(ST_GeomFromWKB(s.g)) FROM shapes s JOIN shapes t ON t.k = s.k
