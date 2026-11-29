SELECT r.zone_id, COUNT(l.id) AS valid FROM points l LEFT JOIN regions r ON ST_Within(ST_GeomFromWKB(l.geom),ST_GeomFromWKB(r.geom)) GROUP BY r.zone_id
