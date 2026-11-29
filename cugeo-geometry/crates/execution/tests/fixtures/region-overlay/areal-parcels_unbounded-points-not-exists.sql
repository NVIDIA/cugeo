SELECT p.id, p.k FROM parcels_unbounded p WHERE NOT EXISTS (SELECT 1 FROM centers r WHERE ST_Intersects(ST_GeomFromWKB(p.g), ST_Buffer(ST_GeomFromWKB(r.g), 0.5)))
