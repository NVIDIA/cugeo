SELECT o_id, CASE WHEN o_id IN (1, 3) THEN v END AS v FROM (SELECT o_id, q_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows) d ORDER BY o_id
