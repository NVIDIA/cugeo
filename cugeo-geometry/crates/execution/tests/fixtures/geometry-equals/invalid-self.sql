SELECT id, ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(a)) AS e FROM invalid
