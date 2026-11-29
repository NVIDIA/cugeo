SELECT d.d_id FROM damaged_csv d WHERE ST_DWithin(ST_GeomFromWKB(d.geometry), ST_MakePoint(0, 0), 10.0) ORDER BY ST_Distance(ST_GeomFromWKB(d.geometry), ST_MakePoint(0, 0)) LIMIT 1
