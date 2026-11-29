SELECT v.id, c.id FROM invalid v LEFT JOIN collapsed c ON ST_Intersects(ST_GeomFromWKB(v.g), ST_MakeValid(ST_GeomFromWKB(c.g)))
