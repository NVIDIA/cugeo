SELECT o.o_id, x.v FROM outer_rows o CROSS JOIN LATERAL (SELECT (SELECT max(b.o_id) FROM outer_rows b) AS v) x ORDER BY o.o_id
