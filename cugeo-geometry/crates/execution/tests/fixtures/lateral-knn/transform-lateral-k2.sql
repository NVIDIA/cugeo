SELECT a.p_id, n.p_id AS near
FROM places a
CROSS JOIN LATERAL (
  SELECT b.p_id FROM places b
  ORDER BY ST_Transform(ST_GeomFromWKB(a.p_geom, 4326), 32618) <-> ST_Transform(ST_GeomFromWKB(b.p_geom, 4326), 32618)
  LIMIT 2
) n
