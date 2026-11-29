CREATE FUNCTION pg_temp.capture(q text) RETURNS jsonb LANGUAGE plpgsql AS $$
DECLARE result jsonb; BEGIN
  EXECUTE 'SELECT jsonb_agg(to_jsonb(t) ORDER BY ordinal) FROM (' || q || ') t' INTO result;
  RETURN jsonb_build_object('outcome','rows','rows',coalesce(result,'[]'::jsonb),'sqlstate','00000');
EXCEPTION WHEN OTHERS THEN RETURN jsonb_build_object('outcome','reference_error',
  'rows','[]'::jsonb,'sqlstate',SQLSTATE,'message',SQLERRM); END $$;
