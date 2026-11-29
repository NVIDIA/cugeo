SELECT r.id FROM sr r WHERE NOT EXISTS (SELECT 1 FROM so o WHERE ST_Intersects(ST_GeomFromWKB(o.g), ST_GeomFromWKB(r.boundary)) AND o.v > 3)
