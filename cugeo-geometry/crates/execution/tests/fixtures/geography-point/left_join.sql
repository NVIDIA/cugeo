SELECT l.id AS a, r.id AS b, l.payload AS left_payload, r.payload AS right_payload,
    ST_Distance(l.location,r.location,l.use_spheroid) AS meters
  FROM authored_left l LEFT JOIN authored_right r ON l.k = r.k
