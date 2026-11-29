SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,x,y,CASE WHEN id = 1 THEN ST_Point(x,y) END AS g FROM ordinates) q ORDER BY payload,id,x,y LIMIT 7
