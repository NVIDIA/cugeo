SELECT o_id, 1.0::double precision / (o_id::double precision - 2.0::double precision) AS v FROM outer_rows WHERE o_id <> 2 ORDER BY o_id
