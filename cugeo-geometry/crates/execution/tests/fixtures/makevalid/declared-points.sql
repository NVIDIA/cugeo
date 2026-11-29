SELECT p.id, ST_MakeValid(ST_GeomFromWKB(p.g)) FROM pts p
