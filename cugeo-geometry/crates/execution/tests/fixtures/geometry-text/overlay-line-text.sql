SELECT p.id, ST_AsText(ST_Intersection(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'), ST_GeomFromText('POLYGON((1 0,2 0,2 1,1 1,1 0))'))) FROM points p ORDER BY p.id LIMIT 2
