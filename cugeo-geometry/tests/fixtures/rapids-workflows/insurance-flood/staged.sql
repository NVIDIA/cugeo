CREATE TEMP VIEW insurance_clipped AS
SELECT p.parcel_id, p.policy_class, ST_Area(g.geom) AS parcel_area, g.geom
FROM parcels p CROSS JOIN (
    SELECT ST_Union(ST_GeomFromWKB(geometry, 0)) AS geom FROM admin_boundary
) a
CROSS JOIN LATERAL (SELECT ST_Intersection(ST_GeomFromWKB(p.geometry, 0),
                                            a.geom) AS geom) g
WHERE ST_GeometryType(g.geom) IN ('ST_Polygon', 'ST_MultiPolygon')
  AND ST_Area(g.geom) > 0;

CREATE TEMP VIEW insurance_hits AS
SELECT p.parcel_id, p.policy_class, p.parcel_area, z.zone_id,
       z.zone_type, p.geom
FROM insurance_clipped p JOIN flood_zones z
  ON ST_Intersects(p.geom, ST_GeomFromWKB(z.geometry, 0));

CREATE TEMP VIEW insurance_candidates AS
SELECT p.* FROM insurance_clipped p
WHERE EXISTS (SELECT 1 FROM insurance_hits h WHERE h.parcel_id = p.parcel_id);

CREATE TEMP VIEW insurance_exposure AS
SELECT p.parcel_id, p.policy_class, p.parcel_area, z.zone_id,
       z.zone_type, g.geom
FROM insurance_candidates p JOIN flood_zones z
  ON ST_Intersects(p.geom, ST_GeomFromWKB(z.geometry, 0))
CROSS JOIN LATERAL (SELECT ST_Intersection(p.geom,
                                           ST_GeomFromWKB(z.geometry, 0)) AS geom) i
CROSS JOIN LATERAL (SELECT CASE WHEN ST_GeometryType(i.geom) = 'ST_GeometryCollection'
    THEN ST_UnaryUnion(ST_CollectionExtract(i.geom, 3)) ELSE i.geom END AS geom) g
WHERE ST_GeometryType(g.geom) IN ('ST_Polygon', 'ST_MultiPolygon')
  AND NOT ST_IsEmpty(g.geom);

CREATE TEMP VIEW insurance_ratios AS
SELECT e.*, ST_Area(e.geom) AS wet_area,
       ST_Area(e.geom) / e.parcel_area AS flood_ratio FROM insurance_exposure e;

CREATE TEMP VIEW insurance_qualifying AS
SELECT * FROM insurance_ratios WHERE flood_ratio >= 0.15::double precision;

CREATE TEMP VIEW insurance_risk AS
SELECT DISTINCT ON (parcel_id) parcel_id, policy_class, parcel_area,
       zone_id, zone_type, geom, wet_area, flood_ratio
FROM insurance_qualifying ORDER BY parcel_id, flood_ratio DESC, zone_id;
