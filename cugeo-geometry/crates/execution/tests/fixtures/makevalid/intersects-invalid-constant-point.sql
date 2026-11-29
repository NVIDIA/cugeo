SELECT v.id FROM invalid v WHERE ST_Intersects(ST_GeomFromWKB(v.g), ST_GeomFromText('POINT(2 3)'))
