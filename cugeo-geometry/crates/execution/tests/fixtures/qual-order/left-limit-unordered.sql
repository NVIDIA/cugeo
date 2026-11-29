SELECT l.id, r.id FROM delivery_left l LEFT JOIN delivery_right r ON ST_Intersects(ST_GeomFromWKB(l.geom), r.geom) LIMIT 1
