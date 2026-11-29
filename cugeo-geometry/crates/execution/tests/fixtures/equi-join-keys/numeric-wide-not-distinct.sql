SELECT l.id, r.id, ST_IsEmpty(ST_GeomFromWKB(l.geom)) AS e FROM lk l LEFT JOIN rk r ON l.d18 * l.d18 * l.d2 IS NOT DISTINCT FROM r.d18 * r.d18 * r.d3
