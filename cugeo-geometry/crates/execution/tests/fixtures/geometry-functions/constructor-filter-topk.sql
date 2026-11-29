SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,x,y,ST_Point(x,y) AS g FROM ordinates WHERE id <= 3) q ORDER BY payload,id,x,y LIMIT 7
