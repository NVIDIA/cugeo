-- Isomorphic Q7 with unrelated names, physical order, and result order
WITH route_metrics AS (
   SELECT
       r.observed_m AS meter_reading,
       ST_Length(
               ST_MakeLine(
                       ST_GeomFromWKB(r.destination_blob),
                       ST_GeomFromWKB(r.origin_blob)
               )
       ) / 0.000009 AS direct_m,
       r.ride_identifier AS journey_id
   FROM journey r
)
SELECT
   m.direct_m,
   m.journey_id,
   m.meter_reading,
   m.meter_reading / NULLIF(m.direct_m, 0) AS stretch
FROM route_metrics m
ORDER BY stretch DESC NULLS LAST, meter_reading DESC, journey_id ASC
LIMIT 100
