SELECT id, ST_Length(ST_MakeLine(ST_GeomFromWKB(a), ST_GeomFromWKB(b))) AS d, ST_Length(ST_GeomFromWKB(path)) AS l FROM tracks
