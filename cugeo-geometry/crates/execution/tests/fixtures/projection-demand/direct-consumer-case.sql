SELECT o_id, CASE WHEN o_id <> 2 THEN 1.0::double precision / (o_id::double precision - 2.0::double precision) ELSE NULL::double precision END AS v FROM outer_rows ORDER BY o_id
