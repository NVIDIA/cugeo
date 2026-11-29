SELECT p.id, r.id, p.k, r.k FROM parcels_unbounded p JOIN centers r ON ST_Intersects(ST_GeomFromWKB(p.g), ST_Envelope(ST_Buffer(ST_GeomFromWKB(r.g), 0.5)))
