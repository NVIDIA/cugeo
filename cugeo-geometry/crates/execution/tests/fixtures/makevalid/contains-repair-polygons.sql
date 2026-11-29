SELECT s.id FROM shapes s WHERE s.id NOT IN (4, 5, 6, 9, 19) AND ST_Contains(ST_GeomFromText('POLYGON((0 0,10 0,10 10,0 10,0 0))'), ST_MakeValid(ST_GeomFromWKB(s.g)))
