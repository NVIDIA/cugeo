SELECT ST_Envelope(ST_Collect(ST_MakePoint(x, y))) AS g FROM ordinates WHERE payload = 'e'
