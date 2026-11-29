SELECT o_id, q_id FROM (SELECT o_id, q_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows) d WHERE v > 0 OR o_id = 2 ORDER BY o_id
