SELECT id, CASE WHEN id % 2 = 0 THEN ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b)) END AS e FROM pairs
