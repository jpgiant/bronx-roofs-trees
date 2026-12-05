-- Extension and schemas. Safe to run more than once.
CREATE EXTENSION IF NOT EXISTS postgis;

CREATE SCHEMA IF NOT EXISTS raw;      -- source tables as published
CREATE SCHEMA IF NOT EXISTS geom;     -- buildings, roof faces, crowns
CREATE SCHEMA IF NOT EXISTS ml;       -- training chips and canopy predictions
CREATE SCHEMA IF NOT EXISTS results;  -- solar, canopy per tract, planting zones, map views

CREATE TABLE IF NOT EXISTS raw.source_log (
    source       text NOT NULL,
    url          text,
    retrieved_at timestamptz NOT NULL DEFAULT now(),
    rows         integer,
    licence      text,
    note         text
);

CREATE TABLE IF NOT EXISTS results.run (
    run_id     serial PRIMARY KEY,
    step       text NOT NULL,
    params     jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT now()
);
