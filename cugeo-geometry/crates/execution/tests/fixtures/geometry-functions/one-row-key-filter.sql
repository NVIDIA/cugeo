SELECT id, ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromWKB(b))) AS l, ST_Distance(ST_GeomFromWKB(a), ST_GeomFromWKB(b)) AS d FROM legs WHERE id = 1
