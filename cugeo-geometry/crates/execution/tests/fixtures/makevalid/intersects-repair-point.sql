SELECT s.id FROM shapes s WHERE ST_Intersects(ST_GeomFromText('POINT(2 3)'), ST_MakeValid(ST_GeomFromWKB(s.g)))
