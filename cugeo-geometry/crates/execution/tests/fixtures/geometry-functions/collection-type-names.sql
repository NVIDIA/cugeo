SELECT id, GeometryType(ST_GeomFromWKB(geom)) AS t, ST_GeometryType(ST_GeomFromWKB(geom)) AS st FROM collections ORDER BY id
