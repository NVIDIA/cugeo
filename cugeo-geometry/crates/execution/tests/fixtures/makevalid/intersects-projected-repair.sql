SELECT t.id, t.r FROM (SELECT s.id, ST_MakeValid(ST_GeomFromWKB(s.g)) AS r FROM shapes s) t WHERE ST_Intersects(t.r, ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))'))
