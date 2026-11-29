SELECT p.id, ST_AsText(ST_Intersection(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'),ST_GeomFromText('POLYGON((1 1,2 1,2 2,1 2,1 1))'))) FROM points p
