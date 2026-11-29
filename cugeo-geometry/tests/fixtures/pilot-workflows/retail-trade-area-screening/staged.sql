CREATE TEMP VIEW retail_candidates AS
SELECT parcel_id, parcel_id % 5 AS zoning, ST_GeomFromWKB(geometry, 0) AS geom
FROM parcels
WHERE ST_GeometryType(ST_GeomFromWKB(geometry, 0)) IN ('ST_Polygon', 'ST_MultiPolygon')
  AND parcel_id % 5 IN (0, 1, 2);

CREATE TEMP VIEW retail_transit_access AS
SELECT station_id, ST_Buffer(ST_GeomFromWKB(geometry, 0), 120.0, 'quad_segs=8') AS geom
FROM transit WHERE geometry IS NOT NULL;

CREATE TEMP VIEW retail_frontage AS
SELECT count(*)::bigint AS segment_count,
       ST_Union(ST_Buffer(ST_GeomFromWKB(geometry, 0), 45.0, 'quad_segs=8')) AS geom
FROM network WHERE geometry IS NOT NULL;

CREATE TEMP VIEW retail_competitors AS
SELECT poi_id, ST_Buffer(ST_GeomFromWKB(geometry, 0), 90.0, 'quad_segs=8') AS geom
FROM pois WHERE poi_type = 1 AND geometry IS NOT NULL;

CREATE TEMP VIEW retail_near_transit AS
SELECT c.parcel_id, c.zoning, c.geom FROM retail_candidates c
WHERE EXISTS (
    SELECT 1 FROM retail_transit_access t WHERE ST_Intersects(c.geom, t.geom)
);

CREATE TEMP VIEW retail_near_roads AS
SELECT n.parcel_id, n.zoning, n.geom FROM retail_near_transit n
WHERE EXISTS (
    SELECT 1 FROM retail_frontage f WHERE ST_Intersects(n.geom, f.geom)
);

CREATE TEMP VIEW retail_safe_sites AS
SELECT r.parcel_id, r.zoning, r.geom FROM retail_near_roads r
WHERE NOT EXISTS (
    SELECT 1 FROM retail_competitors k WHERE ST_Intersects(r.geom, k.geom)
);

CREATE TEMP VIEW retail_trade_areas AS
SELECT (parcel_id / 250)::text AS submarket, count(*)::bigint AS parcel_count, ST_Union(geom) AS geom
FROM retail_safe_sites
GROUP BY (parcel_id / 250)::text;
