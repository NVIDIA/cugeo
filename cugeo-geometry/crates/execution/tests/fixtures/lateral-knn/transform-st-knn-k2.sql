SELECT a.p_id, b.p_id AS near
FROM places a JOIN places b ON ST_KNN(ST_Transform(ST_GeomFromWKB(a.p_geom, 4326), 32618), ST_Transform(ST_GeomFromWKB(b.p_geom, 4326), 32618), 2, FALSE)
