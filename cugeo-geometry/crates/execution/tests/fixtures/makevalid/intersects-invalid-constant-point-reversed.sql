SELECT v.id FROM invalid v WHERE ST_Intersects(ST_GeomFromText('POINT(2 3)'), ST_GeomFromWKB(v.g))
