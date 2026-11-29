SELECT id, GeometryType(ST_GeomFromWKB(geom)) AS t, ST_GeometryType(ST_GeomFromWKB(geom)) AS st FROM plain ORDER BY id
