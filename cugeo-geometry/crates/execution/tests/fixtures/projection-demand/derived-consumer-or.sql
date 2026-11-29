SELECT o_id, CASE WHEN o_id = 2 OR v > 0 THEN q_id END AS p FROM (SELECT o_id, q_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows) d ORDER BY o_id
