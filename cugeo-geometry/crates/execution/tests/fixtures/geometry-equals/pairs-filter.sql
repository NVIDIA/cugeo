SELECT id FROM pairs WHERE ST_Equals(ST_GeomFromWKB(a), ST_GeomFromWKB(b))
