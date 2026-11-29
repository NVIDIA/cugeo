SELECT s.id, t.id FROM shapes s JOIN shapes t ON t.k = s.k WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(t.g)), ST_MakeValid(ST_GeomFromWKB(s.g)))
