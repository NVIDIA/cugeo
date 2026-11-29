SELECT c.id, v.id, e.id FROM invalid v JOIN shapes e ON e.k = 7 JOIN collapsed c ON ST_Intersects(ST_MakeValid(ST_GeomFromWKB(c.g)), ST_Union(ST_GeomFromWKB(v.g), ST_GeomFromWKB(e.g)))
