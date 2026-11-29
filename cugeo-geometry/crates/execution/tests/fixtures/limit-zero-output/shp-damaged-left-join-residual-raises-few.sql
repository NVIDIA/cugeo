SELECT d.d_id, p.p_id FROM damaged_shp d LEFT JOIN points p ON ST_DWithin(ST_GeomFromWKB(p.p_geom), ST_GeomFromWKB(d.geometry), 1.0) AND 1.0::float8 / (d.d_id - 2) > -1e300 LIMIT 100
