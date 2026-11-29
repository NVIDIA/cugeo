WITH authored(id,value) AS (VALUES
 ('point-zm','POINT ZM (181 91 2 3)'::geometry),
 ('point-m','POINT M (-0 -0 7)'::geometry),
 ('point-empty','POINT Z EMPTY'::geometry),
 ('line-empty','LINESTRING M EMPTY'::geometry),
 ('polygon-empty-zm','POLYGON ZM EMPTY'::geometry),
 ('line-z','LINESTRING Z (380 -380 3,-380 380 -4)'::geometry),
 ('polygon-m','POLYGON M ((181 91 2,183 91 3,183 93 4,181 93 5,181 91 2))'::geometry)),
crs(id,srid) AS (VALUES ('default',0),('wgs84',4326),('nad83',4269))
SELECT jsonb_build_object('id',a.id,'crs_label',c.id,'input',encode(ST_AsEWKB(ST_SetSRID(a.value,c.srid)),'hex'),
                   'result',encode((ST_SetSRID(a.value,c.srid)::geography)::bytea,'hex'))
FROM authored a CROSS JOIN crs c ORDER BY a.id,c.id;
