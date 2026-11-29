SELECT l.id, e.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l LEFT JOIN ek e ON l.i4 < e.i4
