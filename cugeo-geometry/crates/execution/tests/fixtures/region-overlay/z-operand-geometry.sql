SELECT z.id, ST_Intersection(ST_GeomFromWKB(z.g), ST_GeomFromText('POLYGON((1 1, 9 1, 9 2.5, 1 2.5, 1 1))')) AS g FROM zs z
