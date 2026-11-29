SELECT s.id, ST_Area(ST_MakeValid(ST_GeomFromWKB(s.g))) FROM shapes s WHERE s.id NOT IN (4, 5, 9, 19)
