SELECT id, ST_SRID(u) AS s, ST_AsEWKB(ST_Envelope(u), 'XDR') AS e FROM (SELECT id, ST_Union(ST_Buffer(g, 1.0), ST_Buffer(g, 2.0)) AS u FROM registered) AS t
