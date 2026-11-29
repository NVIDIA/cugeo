SELECT ST_IsEmpty(ST_Buffer(ST_MakePoint(0, 0), 'NaN'::float8)) FROM qa
