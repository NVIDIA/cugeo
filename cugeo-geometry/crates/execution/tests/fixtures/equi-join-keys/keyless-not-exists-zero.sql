SELECT l.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l WHERE NOT EXISTS (SELECT 1 FROM ek e WHERE e.i4 > l.i4)
