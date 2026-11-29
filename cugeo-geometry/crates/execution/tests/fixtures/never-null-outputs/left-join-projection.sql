SELECT p.id, z.key, z.key IS NULL AS unmatched FROM pts p LEFT JOIN zns z ON ST_Intersects(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom))
