SELECT p.id, z.key, ST_IsEmpty(ST_GeomFromWKB(p.geom)) AS e FROM vals p JOIN (SELECT key, key % 2 AS par, CASE WHEN key % 3 <> 0 THEN key - 1 END AS k FROM zns) z ON p.i8 IS NOT DISTINCT FROM z.k
