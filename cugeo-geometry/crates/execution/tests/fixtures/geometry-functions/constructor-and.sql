SELECT id,payload,ST_Point(x,y) AS g FROM ordinates WHERE id=1 AND ST_Y(ST_Point(x,1::float8 / (id-2)::float8)) < 0
