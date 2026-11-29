SELECT q.q_id, ST_Distance(ST_GeomFromWKB(q.q_geom), n.g) AS d
FROM queries q
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(t.t_geom) AS g FROM targets t WHERE t.t_id IN (11, 12, 13, 15, 18)
  ORDER BY ST_GeomFromWKB(q.q_geom) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 2
) n
