SELECT d.o_id, d.v FROM (SELECT o.o_id, 1.0::double precision / (o.o_id::double precision - 2.0::double precision) AS v FROM outer_rows o) d WHERE d.o_id <> 2 ORDER BY d.o_id
