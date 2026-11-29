SELECT o.id, ST_IsEmpty(ST_GeomFromWKB(o.g)) AS e FROM so o WHERE NOT EXISTS (SELECT 1 FROM sr r WHERE ST_Within(ST_GeomFromWKB(o.g), ST_GeomFromWKB(r.boundary)))
