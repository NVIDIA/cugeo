SELECT fp_id FROM footprints WHERE ST_Intersects(ST_GeomFromText('POLYGON ((0 0, 10 0, 10 10, 0 10, 0 0))'), ST_GeomFromWKB(footprint)) ORDER BY fp_id
