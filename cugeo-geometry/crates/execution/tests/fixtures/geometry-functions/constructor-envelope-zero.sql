SELECT id,payload,ST_MakeEnvelope(x1,y1,x2,y2) AS g FROM bounds LIMIT 0
