SELECT c.id, d.id FROM collapsed c JOIN collapsed d ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(c.g)), ST_MakeValid(ST_GeomFromWKB(d.g)))
