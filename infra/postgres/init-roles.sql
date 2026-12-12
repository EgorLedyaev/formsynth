-- FormSynth PostgreSQL 16 Role & Privilege Bootstrap
-- Executed automatically by postgres:16-alpine via /docker-entrypoint-initdb.d/01-init-roles.sql
-- Idempotently creates the restricted runtime role (NOBYPASSRLS) and grants privileges.

\set app_user 'formsynth_app'
\set app_password 'change-me-app'
\getenv app_user POSTGRES_APP_USER
\getenv app_password POSTGRES_APP_PASSWORD

SELECT set_config('formsynth.init_app_user', :'app_user', false);
SELECT set_config('formsynth.init_app_password', :'app_password', false);

DO $$
DECLARE
    v_app_user text := COALESCE(
        NULLIF(current_setting('formsynth.init_app_user', true), ''),
        'formsynth_app'
    );
    v_app_password text := COALESCE(
        NULLIF(current_setting('formsynth.init_app_password', true), ''),
        'change-me-app'
    );
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = v_app_user) THEN
        EXECUTE format(
            'CREATE ROLE %I WITH NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS LOGIN PASSWORD %L',
            v_app_user,
            v_app_password
        );
    ELSE
        EXECUTE format(
            'ALTER ROLE %I WITH NOSUPERUSER NOCREATEDB NOCREATEROLE NOBYPASSRLS LOGIN PASSWORD %L',
            v_app_user,
            v_app_password
        );
    END IF;

    EXECUTE format('GRANT CONNECT ON DATABASE %I TO %I', current_database(), v_app_user);
    EXECUTE format('GRANT USAGE ON SCHEMA public TO %I', v_app_user);
    EXECUTE format('GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA public TO %I', v_app_user);
    EXECUTE format('GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO %I', v_app_user);
    EXECUTE format(
        'ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO %I',
        current_user,
        v_app_user
    );
    EXECUTE format(
        'ALTER DEFAULT PRIVILEGES FOR ROLE %I IN SCHEMA public GRANT USAGE, SELECT ON SEQUENCES TO %I',
        current_user,
        v_app_user
    );
END
$$;
