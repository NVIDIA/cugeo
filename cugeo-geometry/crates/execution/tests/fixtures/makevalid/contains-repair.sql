SELECT s.id FROM shapes s WHERE ST_Contains(ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))'), ST_MakeValid(ST_GeomFromWKB(s.g)))
