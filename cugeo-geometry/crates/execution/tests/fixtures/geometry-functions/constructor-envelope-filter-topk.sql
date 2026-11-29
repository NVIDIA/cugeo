SELECT id,payload,g,ST_NPoints(g) AS n FROM (SELECT id,payload,x1,y1,x2,y2,ST_MakeEnvelope(x1,y1,x2,y2) AS g FROM bounds WHERE id <= 3) q ORDER BY payload,id,x1,y1,x2,y2 LIMIT 7
