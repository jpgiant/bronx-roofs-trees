-- Processing tiles for the height rasters. Safe to run more than once.
CREATE TABLE IF NOT EXISTS results.grid_tiles (
    tile_id  text PRIMARY KEY,
    files    integer,                  -- LiDAR files read
    points   bigint,                   -- points after filtering
    seconds  double precision,
    error    text,                     -- NULL when the tile finished
    done_at  timestamptz NOT NULL DEFAULT now(),
    geom     geometry(Polygon, 6538)
);
