SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,CASE WHEN id = 1 THEN ST_MakePoint(x,y) ELSE ST_GeomFromWKB(geom) END AS g FROM ordinates) q
