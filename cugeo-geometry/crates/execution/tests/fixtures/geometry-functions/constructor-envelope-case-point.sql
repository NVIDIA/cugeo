SELECT id,payload,g,ST_NPoints(g) AS n FROM (SELECT id,payload,CASE WHEN id <= 2 THEN ST_MakeEnvelope(x1,y1,x2,y2) ELSE ST_Point(x1,y1) END AS g FROM bounds) q
