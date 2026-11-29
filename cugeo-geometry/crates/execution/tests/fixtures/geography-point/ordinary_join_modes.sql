SELECT l.id AS a, r.id AS b, l.payload AS left_payload, r.payload AS right_payload,
    ST_Distance(l.location,r.location) AS default_meters,
    ST_Distance(l.location,r.location,true) AS spheroid_meters,
    ST_Distance(l.location,r.location,false) AS sphere_meters
  FROM authored_left l JOIN authored_right r ON l.k = r.k
