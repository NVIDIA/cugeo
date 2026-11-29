SELECT id, ST_SRID(g) AS s, ST_AsBinary(g) AS b, ST_AsBinary(g, 'XDR') AS bx, ST_AsEWKB(g) AS e, ST_AsEWKB(g, 'XDR') AS ex FROM registered
