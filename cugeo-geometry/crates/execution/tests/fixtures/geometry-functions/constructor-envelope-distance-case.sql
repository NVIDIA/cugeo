SELECT id,payload,CASE WHEN id NOT IN (5,9) THEN ST_Distance(ST_MakeEnvelope(x1,y1,x2,y2),ST_GeomFromText('POINT(1 2)')) END AS v FROM bounds
