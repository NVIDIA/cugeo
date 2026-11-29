SELECT id, payload, ST_SetSRID(ST_MakePoint(x, y), 4326) AS c FROM ordinates ORDER BY payload
