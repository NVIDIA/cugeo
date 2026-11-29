SELECT o.o_id, x.w FROM outer_rows o INNER JOIN LATERAL (SELECT 1.0::double precision / (o.o_id::double precision - 2.0::double precision) AS w) x ON o.o_id <> 2 ORDER BY o.o_id
