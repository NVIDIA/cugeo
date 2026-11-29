SELECT id, ST_Equals(ST_GeomFromWKB(b), ST_GeomFromWKB(a)) AS e FROM pairs
