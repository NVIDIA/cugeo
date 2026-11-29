
WITH authored(ordinal,r) AS (VALUES (0,'15928.108674301177'::double precision), (1,'15928.108674301178'::double precision)),
     geometry AS (SELECT ST_GeogFromWKB(decode('0101000020e61000004a0c022b87f65140022b8716d90e2540','hex')) AS a,
                         ST_GeogFromWKB(decode('0105000020e6100000020000000102000000020000004a0c022b87f651407f6abc749358254077be9f1a2fed51407f6abc74935825400102000000020000001d5a643bdfff51406abc749318c424401d5a643bdfff5140022b8716d90e2540','hex')) AS b)
SELECT jsonb_build_array(ordinal,encode(a::bytea,'hex'),encode(b::bytea,'hex'),
                        encode(float8send(r),'hex'),ST_DWithin(a,b,r,true),ST_DWithin(b,a,r,true))
FROM authored CROSS JOIN geometry ORDER BY ordinal;
