SELECT id, ST_Equals(ST_GeomFromText('POINT(1 2)'), ST_GeomFromWKB(b)) AS e FROM pairs
