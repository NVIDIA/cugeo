SELECT o.o_id FROM outer_rows o CROSS JOIN LATERAL (SELECT 1.0::double precision / (o.o_id::double precision - 2.0::double precision) AS w) x ORDER BY o.o_id
