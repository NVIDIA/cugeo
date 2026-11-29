SELECT s.id, t.id FROM shapes s JOIN shapes t ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(s.g)), ST_MakeValid(ST_GeomFromWKB(t.g)))
