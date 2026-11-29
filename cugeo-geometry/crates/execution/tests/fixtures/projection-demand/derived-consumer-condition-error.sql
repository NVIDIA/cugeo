SELECT o_id, CASE WHEN v > 0 THEN 1 ELSE 0 END AS p FROM (SELECT o_id, q_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows) d ORDER BY o_id
