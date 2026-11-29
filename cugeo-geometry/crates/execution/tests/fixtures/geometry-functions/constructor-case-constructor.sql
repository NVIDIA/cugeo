SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,CASE WHEN id = 1 THEN ST_GeomFromWKB(geom) ELSE ST_Point(x,y) END AS g FROM ordinates) q
