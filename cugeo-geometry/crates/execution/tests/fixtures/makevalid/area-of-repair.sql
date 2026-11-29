SELECT s.id, ST_Area(ST_MakeValid(ST_GeomFromWKB(s.g))) FROM shapes s
