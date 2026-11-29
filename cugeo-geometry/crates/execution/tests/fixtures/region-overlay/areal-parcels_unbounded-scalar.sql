SELECT p.id, p.k FROM parcels_unbounded p WHERE ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromText('POINT(1 1)'), 1.5))
