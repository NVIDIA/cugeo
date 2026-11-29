SELECT o.o_id, ST_Distance(ST_GeomFromWKB(q.q_geom), n.g) AS d
FROM outer_rows o LEFT JOIN queries q ON q.q_id = o.q_id
CROSS JOIN LATERAL (
  SELECT ST_GeomFromWKB(t.t_geom) AS g FROM targets t
  ORDER BY ST_GeomFromWKB(q.q_geom) <-> ST_GeomFromWKB(t.t_geom)
  LIMIT 2
) n
