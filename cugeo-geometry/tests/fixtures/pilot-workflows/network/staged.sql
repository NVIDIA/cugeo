CREATE TEMP VIEW network_source AS
SELECT segment_id, ST_GeomFromWKB(geometry, 0) AS geom FROM network;

CREATE TEMP VIEW network_buffered AS
SELECT segment_id, 0::bigint AS "group",
       ST_Buffer(geom, 25.0, 'quad_segs=8') AS geom
FROM network_source;

CREATE TEMP VIEW network_grouped AS
SELECT "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
FROM network_buffered GROUP BY "group";

CREATE TEMP VIEW network_admin_union AS
SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom
FROM admin_boundary;

CREATE TEMP VIEW network_raw_clip AS
SELECT g."group", g.segment_id, ST_Intersects(g.geom, a.geom) AS selected,
       ST_Intersection(g.geom, a.geom) AS geom
FROM network_grouped g CROSS JOIN network_admin_union a;

CREATE TEMP VIEW network_selected_clip AS
SELECT "group", segment_id, geom FROM network_raw_clip WHERE selected;

CREATE TEMP VIEW network_wrong_ungrouped AS
SELECT 0::bigint AS "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
FROM network_buffered;

CREATE TEMP VIEW network_wrong_per_segment AS
SELECT b."group", b.segment_id,
       ST_Equals(ST_Intersection(b.geom, a.geom), c.geom) AS topologically_equal,
       ST_Intersection(b.geom, a.geom) AS geom
FROM network_buffered b CROSS JOIN network_admin_union a
CROSS JOIN network_selected_clip c
WHERE c."group" = b."group" AND ST_Intersects(b.geom, a.geom);
