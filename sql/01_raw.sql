-- Raw tables filled by code rather than geopandas replace. Safe to run more than once.
CREATE TABLE IF NOT EXISTS raw.lidar_files (
    filename   text PRIMARY KEY,
    url        text NOT NULL,
    las_gb     double precision,
    laz_mb     double precision,
    points     bigint,
    density    double precision,         -- points per m2 over the full tile
    classes    jsonb,                    -- {"class": count}
    done_at    timestamptz NOT NULL DEFAULT now()
);
