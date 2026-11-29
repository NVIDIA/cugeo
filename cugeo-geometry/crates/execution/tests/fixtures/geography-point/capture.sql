CREATE TEMP TABLE authored_left (
  id integer, k integer, payload text, location geography(Point,4326), use_spheroid boolean
);
CREATE TEMP TABLE authored_right (
  id integer, k integer, payload text, location geography(Point,4326)
);
INSERT INTO authored_left VALUES
  (1, 10, 'new-york', 'POINT(-74 40.7)', true),
  (2, 10, 'new-york duplicate payload', 'POINT(-74 40.7)', false),
  (3, 20, 'empty', 'POINT EMPTY', true),
  (4, 20, 'null coordinate', NULL, false),
  (5, 30, 'null mode', 'POINT(180 0)', NULL),
  (6, 30, 'dateline', 'POINT(179.99 0)', false),
  (7, 40, 'north pole', 'POINT(0 90)', true),
  (8, 50, 'unmatched', 'POINT(1 2)', true);
INSERT INTO authored_right VALUES
  (11, 10, 'los-angeles', 'POINT(-118.24 34.05)'),
  (12, 10, 'local', 'POINT(-74.01 40.71)'),
  (13, 20, 'empty counterpart', 'POINT EMPTY'),
  (14, 20, 'nonnull counterpart', 'POINT(0 0)'),
  (15, 30, 'other side', 'POINT(-179.99 0)'),
  (16, 40, 'north pole fixed longitude', 'POINT(145 90)');

WITH actual AS (
  SELECT l.id AS a, r.id AS b, l.payload AS left_payload, r.payload AS right_payload,
    ST_Distance(l.location,r.location,l.use_spheroid) AS meters
  FROM authored_left l LEFT JOIN authored_right r ON l.k = r.k
)
SELECT jsonb_build_object('case','left_join','row',to_jsonb(actual))
FROM actual ORDER BY a,b;

WITH actual AS (
  SELECT id, payload,
    CASE WHEN use_spheroid IS NULL THEN NULL
         ELSE ST_Distance(location,'POINT(-180 0)'::geography,use_spheroid) END AS meters
  FROM authored_left
  WHERE k >= 20
)
SELECT jsonb_build_object('case','filter_and_broadcast','row',to_jsonb(actual))
FROM actual ORDER BY id;

WITH actual AS (
  SELECT l.id AS a, r.id AS b, l.payload AS left_payload, r.payload AS right_payload,
    ST_Distance(l.location,r.location) AS default_meters,
    ST_Distance(l.location,r.location,true) AS spheroid_meters,
    ST_Distance(l.location,r.location,false) AS sphere_meters
  FROM authored_left l JOIN authored_right r ON l.k = r.k
)
SELECT jsonb_build_object('case','ordinary_join_modes','row',to_jsonb(actual))
FROM actual ORDER BY a,b;
