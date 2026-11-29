SELECT o_id, q_id, v FROM (SELECT o_id, q_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows) d WHERE o_id <> 2 AND (v > 0.4 OR v < 0) ORDER BY o_id
