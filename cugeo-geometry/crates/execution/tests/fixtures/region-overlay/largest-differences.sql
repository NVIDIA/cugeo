SELECT a.id, b.id, ST_Area(ST_Difference(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) AS d FROM ra a JOIN rb b ON a.k = b.k ORDER BY d DESC NULLS LAST, a.id, b.id LIMIT 6
