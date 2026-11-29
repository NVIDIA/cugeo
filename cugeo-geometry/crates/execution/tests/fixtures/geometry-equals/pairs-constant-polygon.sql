SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromText('POLYGON((0 3,4 3,4 0,0 0,0 3))')) AS e FROM pairs
