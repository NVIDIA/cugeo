SELECT id,payload,CASE WHEN id = 2 THEN ST_X(ST_Point(x,1::float8 / (id-2)::float8)) ELSE 0::float8 END AS v FROM ordinates
