SELECT a.id, b.id, CASE WHEN a.id < 10 OR a.id > 11 THEN ST_NPoints(ST_Intersection(ST_GeomFromWKB(a.g), ST_GeomFromWKB(b.g))) END AS n FROM ra a JOIN rb b ON a.k = b.k
