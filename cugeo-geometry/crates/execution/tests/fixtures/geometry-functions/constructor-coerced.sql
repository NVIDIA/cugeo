SELECT id,payload,x,y,ST_Point(id,y) AS g,ST_X(ST_Point(id,y)) AS gx,ST_Y(ST_Point(id,y)) AS gy, ST_IsEmpty(ST_Point(id,y)) AS e,ST_NPoints(ST_Point(id,y)) AS n FROM ordinates ORDER BY payload
