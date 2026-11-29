SELECT p.id, ST_AsText(ST_GeomFromText('POINT(0.1 -0.0)'), 3), ST_AsEWKT(ST_GeomFromText('POLYGON((0 0, 1 0, 1 1, 0 0))')) FROM points p
