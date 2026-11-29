SELECT q.q_id, ST_Distance(ST_GeomFromWKB(q.q_geom), n.g) AS d
FROM queries q,
LATERAL (
  SELECT ST_GeomFromWKB(t.t_geom) AS g FROM targets t
  ORDER BY ST_GeomFromWKB(q.q_geom) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 20
) n
