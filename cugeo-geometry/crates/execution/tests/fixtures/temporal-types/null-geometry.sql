SELECT id, ST_IsEmpty(COALESCE(NULL::geometry, ST_GeomFromWKB(geom))), ST_Area(NULL::geometry), ST_Intersects(ST_GeomFromWKB(geom), NULL::geometry) IS NULL FROM tt
