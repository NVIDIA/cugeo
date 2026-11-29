SELECT id,payload,COALESCE(CASE WHEN id IN (5,9) THEN false END,ST_DWithin(g,ST_GeomFromText('POINT(1 2)'),1)) AS v FROM (SELECT id,payload,ST_MakeEnvelope(x1,y1,x2,y2) AS g FROM bounds) q
