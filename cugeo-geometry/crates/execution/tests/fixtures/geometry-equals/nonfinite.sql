SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b)) AS e FROM nonfinite
