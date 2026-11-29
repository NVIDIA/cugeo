SELECT s.id, s.owner, ST_Centroid(ST_MakeValid(ST_GeomFromWKB(s.g))) FROM shapes s WHERE s.id NOT IN (4, 5, 9, 19)
