SELECT id, EXTRACT(JULIAN FROM seen) AS j, EXTRACT(j FROM seen) AS jj, date_part('julian', seen) AS dj, date_part('JD', seen) AS djd FROM shapes ORDER BY id
