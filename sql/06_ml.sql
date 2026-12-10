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

-- U-Net and NDVI scores on the test blocks
CREATE TABLE IF NOT EXISTS results.ml_scores (
    model         text NOT NULL,           -- unet, ndvi, lidar_labels
    reference     text NOT NULL,           -- labels (LiDAR) or landcover (NYC 2017)
    split         text NOT NULL,
    threshold     double precision,        -- unet probability or NDVI cut-off, picked on val
    cells         bigint,
    iou_pct       double precision,
    precision_pct double precision,
    recall_pct    double precision,
    f1_pct        double precision,
    created       timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (model, reference, split)
);

-- canopy change per tract between two U-Net maps (both cleaned the same way)
CREATE TABLE IF NOT EXISTS results.tract_canopy_change (
    geoid        text PRIMARY KEY,
    year0        int,
    year1        int,
    land_m2      double precision,
    canopy0_pct  double precision,
    canopy1_pct  double precision,
    lost_m2      double precision,         -- lost patches >= min_change_m2
    gained_m2    double precision,
    change_pts   double precision,         -- canopy1_pct - canopy0_pct
    noise_pts    double precision,         -- change expected from stable-area noise
    adjusted_pts double precision,         -- change_pts - noise_pts
    beyond_noise boolean                   -- abs(adjusted_pts) >= min_change_pts
);

-- per LiDAR crown: share mapped as canopy in both U-Net maps
CREATE TABLE IF NOT EXISTS results.crown_change (
    tree_id        text PRIMARY KEY,       -- geom.crowns key
    year0          int,
    year1          int,
    height_m       double precision,
    area_m2        double precision,
    share0         double precision,       -- crown cells mapped as canopy, training year
    share1         double precision,       -- same, apply year
    status         text,                   -- kept / thinned / possible / removed / not_seen
    ref_loss_share double precision        -- 2017-2021 reference loss share (checks only)
);

CREATE OR REPLACE VIEW results.crown_change_map AS
SELECT c.tree_id, c.status, c.share0, c.share1, c.height_m, c.area_m2, g.geom
FROM results.crown_change c JOIN geom.crowns g USING (tree_id);
