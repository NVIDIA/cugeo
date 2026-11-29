SELECT id, ST_X(ST_GeomFromWKB(qa.geom)) AS e FROM qa WHERE (b = 0 OR a / b > 0) AND CASE WHEN g <> 0 THEN f / g < 5 ELSE true END
