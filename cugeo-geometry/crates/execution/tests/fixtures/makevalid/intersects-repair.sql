SELECT s.id, s.k, s.owner FROM shapes s WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(s.g)), ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))'))
