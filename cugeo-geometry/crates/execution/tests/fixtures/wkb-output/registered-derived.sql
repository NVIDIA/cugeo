SELECT id, ST_SRID(ST_Envelope(g)) AS s, ST_AsEWKB(ST_Envelope(g)) AS e, ST_AsEWKB(ST_Centroid(g), 'XDR') AS c FROM registered
