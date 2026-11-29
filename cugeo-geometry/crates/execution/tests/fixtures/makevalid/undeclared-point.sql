SELECT m.id, ST_MakeValid(ST_GeomFromWKB(m.g)) FROM mixed m
