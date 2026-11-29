SELECT id,payload,COALESCE(CASE WHEN id IN (5,9) THEN 0::float8 END,ST_Distance(g,ST_GeomFromText('POINT(1 2)'))) AS v FROM (SELECT id,payload,ST_MakeEnvelope(x1,y1,x2,y2) AS g FROM bounds) q
