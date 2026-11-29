SELECT q.q_id, n.v
FROM queries q
CROSS JOIN LATERAL (
  SELECT ST_Distance(ST_GeomFromWKB(t.t_geom), ST_GeomFromText('POINT(0 0)')) / (t.t_id - 16)::float8 AS v
  FROM targets t
  ORDER BY ST_GeomFromWKB(q.q_geom) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 1
) n
WHERE q.q_id = 1
