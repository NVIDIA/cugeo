CREATE TEMP VIEW flood_repaired AS
SELECT building_id, occupants, ST_MakeValid(ST_GeomFromWKB(geometry, 0)) AS geom
FROM buildings;

CREATE TEMP VIEW flood_joined AS
SELECT b.building_id, b.occupants, z.zone_id, z.severity, b.geom
FROM flood_repaired b JOIN flood_zones z
  ON z.geometry IS NOT NULL AND ST_Intersects(b.geom, ST_GeomFromWKB(z.geometry, 0));

CREATE TEMP VIEW flood_selected AS
SELECT b.building_id, b.occupants, b.geom FROM flood_repaired b
WHERE EXISTS (SELECT 1 FROM flood_joined j WHERE j.building_id = b.building_id);

CREATE TEMP VIEW flood_risk_zones AS
SELECT building_id, occupants, ST_Buffer(ST_Centroid(geom), 50.0, 'quad_segs=8') AS geom
FROM flood_selected;
