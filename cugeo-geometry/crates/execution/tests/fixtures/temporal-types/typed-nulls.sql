SELECT id, NULL::numeric(10,2), NULL::varchar(5), NULL::timestamp(3), NULL::date, CASE WHEN i4 > 0 THEN 1.5 ELSE NULL::numeric(10,2) END, ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
