SELECT a.id,a.payload,b.id AS target,ST_Point(a.x,a.y) AS g FROM ordinates a JOIN flat b ON ST_Intersects(ST_Point(a.x,a.y),ST_Buffer(ST_GeomFromWKB(b.geom),0.5)) WHERE a.id=1
