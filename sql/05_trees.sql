-- Treetops, crowns and canopy per tract. Safe to run more than once.
CREATE TABLE IF NOT EXISTS geom.treetops (
    tree_id    text PRIMARY KEY,           -- <tile_id>_<n>
    tile_id    text NOT NULL,
    height_m   double precision,           -- highest CHM cell in the crown
    geom       geometry(Point, 6538)
);
CREATE INDEX IF NOT EXISTS treetops_gix ON geom.treetops USING gist (geom);
CREATE INDEX IF NOT EXISTS treetops_tile ON geom.treetops (tile_id);

CREATE TABLE IF NOT EXISTS geom.crowns (
    tree_id    text PRIMARY KEY,           -- same key as geom.treetops
    tile_id    text NOT NULL,
    height_m   double precision,
    area_m2    double precision,
    diameter_m double precision,           -- diameter of a circle with the same area
    geom       geometry(MultiPolygon, 6538)
);
CREATE INDEX IF NOT EXISTS crowns_gix ON geom.crowns USING gist (geom);
CREATE INDEX IF NOT EXISTS crowns_tile ON geom.crowns (tile_id);

CREATE TABLE IF NOT EXISTS results.tree_tiles (
    tile_id    text PRIMARY KEY,
    trees      integer,
    seconds    double precision,
    error      text,                       -- NULL when the tile finished
    done_at    timestamptz NOT NULL DEFAULT now()
);

-- canopy from the CHM per tract (land inside the borough boundary)
CREATE TABLE IF NOT EXISTS results.tract_canopy (
    geoid      text PRIMARY KEY,
    land_m2    double precision,
    canopy_m2  double precision,
    canopy_pct double precision,
    canopy_h_m double precision            -- mean height of canopy cells
);
-- results.tract_stats is rebuilt by `rooftree trees` (joins raw tables that ingest replaces)
