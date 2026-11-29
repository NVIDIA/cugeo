SELECT id, ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromText('POINT (1 1)'))) AS l, ST_Length(ST_MakeLine(ST_GeomFromText('POINT (1 1)'), ST_GeomFromWKB(b))) AS r FROM legs ORDER BY id
