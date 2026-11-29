SELECT id,payload,ST_Point(x,1::float8 / (id-2)::float8) AS g FROM ordinates ORDER BY payload LIMIT 2
