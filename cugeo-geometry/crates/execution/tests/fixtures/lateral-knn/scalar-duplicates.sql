SELECT o.o_id, o.q_id, y.v FROM scalar_rows o
CROSS JOIN LATERAL (SELECT o.q_id AS v) x
CROSS JOIN LATERAL (SELECT COALESCE(x.v, o.o_id) AS v) y
ORDER BY o.o_id, o.q_id
