SELECT q.q_id, ST_Distance(ST_Point(ST_Y(ST_GeomFromWKB(q.q_geom)), ST_X(ST_GeomFromWKB(q.q_geom))), n.g) AS d
FROM queries q
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(t.t_geom) AS g FROM targets t
  ORDER BY ST_Point(ST_Y(ST_GeomFromWKB(q.q_geom)), ST_X(ST_GeomFromWKB(q.q_geom))) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 2
) n
