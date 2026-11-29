WITH authored(id,value) AS (VALUES
  ('line-zm','LINESTRING ZM (181 91 2 3, -541 -271 4 5)'::geometry),
  ('polygon-z','POLYGON Z ((181 91 2,183 91 3,183 93 4,181 93 5,181 91 2),(181.5 91.5 6,182 91.5 7,182 92 8,181.5 92 9,181.5 91.5 6))'::geometry),
  ('multipoint-m','MULTIPOINT M (EMPTY,(380 -380 3),(-380 380 -4))'::geometry),
  ('multiline-empty-first','MULTILINESTRING (EMPTY,(180 90,181 91),(0 -90,1 -91))'::geometry),
  ('multipolygon','MULTIPOLYGON (EMPTY,((181 91,183 91,183 93,181 93,181 91)),((361 361,363 361,363 363,361 363,361 361)))'::geometry),
  ('collection-zm','GEOMETRYCOLLECTION ZM (POINT EMPTY,LINESTRING ZM (181 91 2 3,-541 -271 4 5),GEOMETRYCOLLECTION ZM (MULTIPOINT ZM ((180 90 1 2),(181 91 2 3))))'::geometry),
  ('empty-collection','GEOMETRYCOLLECTION EMPTY'::geometry),
  ('empty-polygon','POLYGON EMPTY'::geometry),
  ('null-line',NULL::geometry),
  ('signed-zero','LINESTRING (-0 -0,0 0)'::geometry)),
crs(id,srid) AS (VALUES ('default',0),('wgs84',4326),('nad83',4269))
SELECT jsonb_build_object('id',a.id,'crs_label',c.id,'input',encode(ST_AsEWKB(ST_SetSRID(a.value,c.srid)),'hex'),
                   'result',encode((ST_SetSRID(a.value,c.srid)::geography)::bytea,'hex'))
FROM authored a CROSS JOIN crs c ORDER BY a.id,c.id;
