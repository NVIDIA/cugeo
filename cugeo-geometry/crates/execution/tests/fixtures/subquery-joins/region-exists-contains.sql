SELECT r.id FROM sr r WHERE EXISTS (SELECT 1 FROM so o WHERE ST_Contains(ST_GeomFromWKB(r.boundary), ST_GeomFromWKB(o.g)) AND o.v > 3)
