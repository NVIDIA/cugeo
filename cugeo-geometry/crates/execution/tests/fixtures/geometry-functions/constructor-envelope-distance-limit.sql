SELECT id,payload,ST_Distance(ST_MakeEnvelope(x1,y1,x2,y2),ST_GeomFromText('POINT(1 2)')) AS v FROM bounds ORDER BY payload LIMIT 3
