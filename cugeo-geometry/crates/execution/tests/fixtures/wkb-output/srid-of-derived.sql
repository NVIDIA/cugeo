SELECT id, ST_SRID(ST_Centroid(ST_GeomFromWKB(geom))) AS c, ST_SRID(ST_Envelope(ST_GeomFromWKB(geom))) AS e FROM shapes
