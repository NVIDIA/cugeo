SELECT id, payload,
    CASE WHEN use_spheroid IS NULL THEN NULL
         ELSE ST_Distance(location,'POINT(-180 0)'::geography,use_spheroid) END AS meters
  FROM authored_left
  WHERE k >= 20
