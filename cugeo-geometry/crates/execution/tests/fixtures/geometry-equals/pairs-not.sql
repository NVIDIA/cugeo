SELECT id FROM pairs WHERE NOT ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b))
