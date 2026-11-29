SELECT id,payload,g,ST_NPoints(g) AS n FROM (SELECT id,payload,x1,y1,x2,y2,CASE WHEN id = 1 THEN ST_MakeEnvelope(x1,y1,x2,y2) END AS g FROM bounds) q ORDER BY payload,id,x1,y1,x2,y2 LIMIT 7
