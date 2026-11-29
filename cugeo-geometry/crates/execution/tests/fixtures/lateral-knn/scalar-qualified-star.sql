SELECT x.* FROM outer_rows o CROSS JOIN LATERAL (SELECT o.*) x ORDER BY x.o_id
