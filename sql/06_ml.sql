-- Canopy model inputs and checks. Safe to run more than once.

-- 1 km blocks over the borough with label counts and their split
CREATE TABLE IF NOT EXISTS ml.blocks (
    block_id     text PRIMARY KEY,         -- <x km>_<y km> in EPSG:6538
    split        text NOT NULL CHECK (split IN ('train', 'val', 'test')),
    land_share   double precision,         -- share of the block inside the borough
    canopy_px    bigint,                   -- label 1 cells
    other_px     bigint,                   -- label 0 cells
    ignore_px    bigint,                   -- label 255 cells
    canopy_share double precision,         -- canopy_px / (canopy_px + other_px)
    geom         geometry(Polygon, 6538) NOT NULL
);
CREATE INDEX IF NOT EXISTS blocks_gix ON ml.blocks USING gist (geom);

-- CHM canopy vs NYC 2017 land cover canopy per tract (land inside the borough)
CREATE TABLE IF NOT EXISTS results.tract_landcover (
    geoid    text PRIMARY KEY,
    land_m2  double precision,
    chm_pct  double precision,
    lc_pct   double precision,             -- cells with >= 50% land cover canopy
    diff_pct double precision              -- chm_pct - lc_pct
);
