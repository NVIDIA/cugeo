SELECT q.q_id, AVG(ST_Distance(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(r.r_geom))) AS a
FROM queries q JOIN regions r ON ST_KNN(ST_GeomFromWKB(q.q_geom), ST_GeomFromWKB(r.r_geom), 3, FALSE)
GROUP BY q.q_id
ORDER BY a DESC, q.q_id
LIMIT 2
