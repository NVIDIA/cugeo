SELECT id, GeometryType(ST_GeomFromWKB(geom)) AS t FROM shapes
