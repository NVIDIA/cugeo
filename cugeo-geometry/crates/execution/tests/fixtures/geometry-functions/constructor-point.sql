SELECT id,payload,x,y,ST_Point(x,y) AS g,ST_X(ST_Point(x,y)) AS gx,ST_Y(ST_Point(x,y)) AS gy, ST_IsEmpty(ST_Point(x,y)) AS e,ST_NPoints(ST_Point(x,y)) AS n FROM ordinates ORDER BY payload
