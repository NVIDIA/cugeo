SELECT i AS id, ST_Buffer(ST_GeomFromWKB(g,4326),1.0::float8,'quad_segs=8') AS ewkb FROM retained_wkb WHERE i=2 ORDER BY i
