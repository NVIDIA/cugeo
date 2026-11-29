SELECT DISTINCT z.key IS NULL AS unmatched, p.b FROM vals p LEFT JOIN zns z ON ST_Intersects(ST_GeomFromWKB(p.geom), ST_GeomFromWKB(z.geom))
