SELECT l.id, ST_Area(ST_Intersection(ST_GeomFromWKB(l.g), ST_GeomFromText('POLYGON((1 1, 9 1, 9 2.5, 1 2.5, 1 1))'))) AS a FROM lns_unbounded l
