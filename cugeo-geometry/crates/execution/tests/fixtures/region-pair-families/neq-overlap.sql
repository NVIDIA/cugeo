SELECT l.b_buildingkey AS a, r.b_buildingkey AS b,
       ST_Area(ST_Intersection(ST_GeomFromWKB(l.b_boundary), ST_GeomFromWKB(r.b_boundary))) AS overlap
FROM building l JOIN building r
  ON l.b_buildingkey <> r.b_buildingkey
 AND ST_Intersects(ST_GeomFromWKB(r.b_boundary), ST_GeomFromWKB(l.b_boundary))
