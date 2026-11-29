SELECT s.id, ST_Centroid(ST_MakeValid(ST_GeomFromWKB(s.g))) FROM shapes s
