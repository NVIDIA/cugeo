SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromText('POINT(1 2)')) AS e FROM points
