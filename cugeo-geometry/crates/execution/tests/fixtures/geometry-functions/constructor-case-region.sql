SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,CASE WHEN id = 1 THEN ST_Point(x,y) ELSE ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 0))') END AS g FROM ordinates) q
