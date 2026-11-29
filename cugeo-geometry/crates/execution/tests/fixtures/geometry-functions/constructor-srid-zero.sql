SELECT id,payload,x,y,ST_Point(x,y,0) AS g,ST_X(ST_Point(x,y,0)) AS gx,ST_Y(ST_Point(x,y,0)) AS gy, ST_IsEmpty(ST_Point(x,y,0)) AS e,ST_NPoints(ST_Point(x,y,0)) AS n FROM ordinates ORDER BY payload
