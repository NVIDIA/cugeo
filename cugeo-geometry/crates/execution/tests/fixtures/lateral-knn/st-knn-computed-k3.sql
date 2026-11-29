SELECT q.q_id, ST_Distance(ST_Point(ST_Y(ST_GeomFromWKB(q.q_geom)), ST_X(ST_GeomFromWKB(q.q_geom))), ST_Centroid(ST_GeomFromWKB(t.t_geom))) AS d
FROM queries q JOIN targets t ON ST_KNN(ST_Point(ST_Y(ST_GeomFromWKB(q.q_geom)), ST_X(ST_GeomFromWKB(q.q_geom))), ST_Centroid(ST_GeomFromWKB(t.t_geom)), 3, FALSE)
