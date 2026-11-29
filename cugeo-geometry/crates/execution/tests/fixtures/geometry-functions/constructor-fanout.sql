SELECT id,payload,g,ST_IsEmpty(g) AS e,ST_NPoints(g) AS n FROM (SELECT id,payload,ST_Point(x,y) AS g FROM (SELECT a.id,a.payload,a.x,b.y FROM ordinates a LEFT JOIN ordinates b ON a.id=b.id) q) q
