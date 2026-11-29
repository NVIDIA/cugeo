SELECT id, ST_Equals(ST_Intersection(ST_GeomFromWKB(a), ST_GeomFromText('POLYGON((0 0,4 0,4 4,0 4,0 0))')), ST_GeomFromWKB(b)) AS e FROM clips
