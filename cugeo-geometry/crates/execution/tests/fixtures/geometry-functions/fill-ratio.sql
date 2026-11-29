SELECT id, ST_Area(ST_GeomFromWKB(geom)) / ST_Area(ST_Envelope(ST_GeomFromWKB(geom))) AS fill FROM shapes WHERE ST_Area(ST_Envelope(ST_GeomFromWKB(geom))) > 0 ORDER BY fill DESC, id
