SELECT s.id, ST_MakeValid(ST_GeomFromText('POLYGON((0 0,10 10,10 0,0 10,0 0))')) FROM shapes s WHERE s.id < 4
