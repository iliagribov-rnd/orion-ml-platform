-- Orion: Postgres extensions required by the platform.
-- Runs once on first container start (empty data volume).

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
