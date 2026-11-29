SELECT q.q_id, ST_Distance(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(t.t_geom)) AS d
FROM queries q JOIN targets t ON ST_KNN(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(t.t_geom), 20, FALSE)
