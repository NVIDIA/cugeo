SELECT id,payload,x,y,ST_Point(1,y) AS g,ST_X(ST_Point(1,y)) AS gx,ST_Y(ST_Point(1,y)) AS gy, ST_IsEmpty(ST_Point(1,y)) AS e,ST_NPoints(ST_Point(1,y)) AS n FROM ordinates ORDER BY payload
