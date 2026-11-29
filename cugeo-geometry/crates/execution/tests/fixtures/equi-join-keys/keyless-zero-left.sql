SELECT e.id, l.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM ek e, lk l
