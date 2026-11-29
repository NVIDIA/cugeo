SELECT a.id, ST_IsEmpty(ST_GeomFromWKB(a.geom)) AS ea, ST_IsEmpty(ST_GeomFromWKB(b.geom)) AS eb FROM geoms a JOIN geoms b ON a.id = b.id WHERE a.id % 3 = 0
