SELECT c.id, v.id FROM collapsed c JOIN invalid v ON v.id = c.id % 3 + 1 WHERE ST_Intersects(ST_MakeValid(ST_GeomFromWKB(c.g)), ST_GeomFromWKB(v.g))
