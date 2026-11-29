SELECT ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM (SELECT x, y FROM ordinates WHERE payload IN ('a', 'b', 'i') ORDER BY payload) q
