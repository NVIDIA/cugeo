SELECT q.q_id, COUNT(*) AS n, COUNT(ST_Distance(ST_GeomFromWKB(q.q_geom), n.g)) AS present
FROM queries q
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(t.t_geom) AS g FROM targets t
  ORDER BY ST_GeomFromWKB(q.q_geom) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 5
) n
GROUP BY q.q_id
ORDER BY q.q_id
