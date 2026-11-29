SELECT q.q_id, ST_Distance(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(t.t_geom)) AS d
FROM queries q JOIN (SELECT t_id, t_geom FROM targets WHERE t_id IN (13, 15, 17, 18)) t
  ON ST_KNN(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(t.t_geom), 2, FALSE)
