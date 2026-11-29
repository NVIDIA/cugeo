SELECT l.id, e.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l CROSS JOIN ek e
