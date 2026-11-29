SELECT id,payload,0::float8 AS v FROM bounds WHERE id IN (5,9) OR ST_Distance(ST_MakeEnvelope(x1,y1,x2,y2),ST_GeomFromText('POINT(1 2)')) >= 0
