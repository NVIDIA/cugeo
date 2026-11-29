SELECT p.id, ST_AsEWKT(ST_Intersection(ST_GeomFromText('POLYGON((0 0,1 0,1 1,0 1,0 0))'), ST_GeomFromText('POLYGON((1 0,2 0,2 1,1 1,1 0))')), 2) FROM points p
