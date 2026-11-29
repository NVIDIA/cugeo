SELECT id,f = 'NaN'::float8 AS n,f < 'Infinity'::float8 AS i,'-Infinity'::float8 < f AS m,f = '-0'::float8 AS z FROM edge
