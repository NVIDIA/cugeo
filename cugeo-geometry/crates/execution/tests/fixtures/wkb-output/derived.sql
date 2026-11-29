SELECT id, ST_AsBinary(ST_Envelope(ST_GeomFromWKB(geom))) AS b, ST_AsEWKB(ST_Envelope(ST_GeomFromWKB(geom)), 'XDR') AS e FROM shapes
