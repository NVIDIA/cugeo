WITH
source AS (
    SELECT segment_id, ST_GeomFromWKB(geometry, 0) AS geom FROM network
),
buffered AS (
    SELECT segment_id, 0::bigint AS "group",
           ST_Buffer(geom, 25.0, 'quad_segs=8') AS geom
    FROM source
),
grouped AS (
    SELECT "group", MIN(segment_id) AS segment_id, ST_Union(geom) AS geom
    FROM buffered GROUP BY "group"
),
admin_union AS (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom
    FROM admin_boundary
),
raw_clip AS (
    SELECT g."group", g.segment_id, ST_Intersection(g.geom, a.geom) AS geom,
           ST_Intersects(g.geom, a.geom) AS selected
    FROM grouped g CROSS JOIN admin_union a
)
SELECT "group", segment_id, geom FROM raw_clip WHERE selected;
