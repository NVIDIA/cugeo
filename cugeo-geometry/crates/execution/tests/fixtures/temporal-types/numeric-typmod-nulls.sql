SELECT id, NULL::numeric(5,6), NULL::numeric(3,-1), NULL::numeric(50,2), ST_X(ST_GeomFromWKB(geom)) AS e FROM tt
