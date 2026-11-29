SELECT o.o_id, x.w FROM outer_rows o CROSS JOIN LATERAL (SELECT 1.0::double precision / (o.o_id::double precision - 2.0::double precision) AS w) x WHERE o.o_id <> 2 AND o.o_id <= 3 ORDER BY o.o_id
