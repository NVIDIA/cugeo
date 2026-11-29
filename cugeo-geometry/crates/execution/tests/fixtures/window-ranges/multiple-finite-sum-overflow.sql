SELECT id, SUM(f8) OVER () FROM wr WHERE g = 'edge' AND f8 > 0 AND f8 < 'Infinity'::float8
