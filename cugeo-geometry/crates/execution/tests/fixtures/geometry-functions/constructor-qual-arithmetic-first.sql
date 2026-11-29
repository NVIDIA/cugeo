SELECT payload FROM ordinates WHERE y/(id-3)::float8 + 1+1+1+1+1+1+1+1+1+1 > 100 AND ST_Y(ST_Point(x,1::float8/(id-2)::float8)) < 0
