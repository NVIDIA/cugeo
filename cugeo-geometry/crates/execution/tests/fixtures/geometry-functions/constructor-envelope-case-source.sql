SELECT id,payload,g,ST_NPoints(g) AS n FROM (SELECT id,payload,CASE WHEN id = 1 THEN ST_MakeEnvelope(x1,y1,x2,y2) ELSE ST_GeomFromWKB(geom) END AS g FROM bounds) q
