-- Annual solar energy per roof face. Safe to run more than once.
CREATE TABLE IF NOT EXISTS results.roof_solar (
    bid               integer NOT NULL,     -- geom.roof_faces.bid
    face_id           integer NOT NULL,
    tile_id           text,
    n_points          integer,              -- sample points on the face
    svf               double precision,     -- open share of the sky above the face, with trees
    svf_no_trees      double precision,
    open_kwh_m2       double precision,     -- yearly light on the face with no obstacles
    no_trees_kwh_m2   double precision,     -- buildings shade only
    kwh_m2            double precision,     -- buildings and trees shade
    tree_loss_pct     double precision,     -- share lost to trees (vs no_trees_kwh_m2)
    building_loss_pct double precision,     -- share lost to buildings (vs open_kwh_m2)
    usable            boolean,              -- slope, size and orientation fit panels
    usable_m2         double precision,     -- panel area
    kwh_year          double precision,     -- electricity per year, with trees
    kwh_year_no_trees double precision,
    PRIMARY KEY (bid, face_id)
);
CREATE INDEX IF NOT EXISTS roof_solar_tile ON results.roof_solar (tile_id);

CREATE TABLE IF NOT EXISTS results.solar_tiles (
    tile_id     text PRIMARY KEY,
    faces       integer,
    seconds     double precision,
    error       text,                       -- NULL when the tile finished
    done_at     timestamptz NOT NULL DEFAULT now()
);

-- one row per building; buildings built after the survey are not assessed
CREATE OR REPLACE VIEW results.building_solar AS
SELECT b.bid,
       b.bin,
       CASE WHEN b.status = 'after_survey' THEN 'not_assessed' ELSE b.status END AS status,
       count(s.face_id) FILTER (WHERE s.usable)                    AS usable_faces,
       coalesce(sum(s.usable_m2), 0)                               AS usable_m2,
       coalesce(sum(s.kwh_year), 0)                                AS kwh_year,
       coalesce(sum(s.kwh_year_no_trees), 0)                       AS kwh_year_no_trees,
       CASE WHEN sum(s.kwh_year_no_trees) > 0
            THEN 100 * (1 - sum(s.kwh_year) / sum(s.kwh_year_no_trees)) END AS tree_loss_pct
FROM results.roof_buildings b
LEFT JOIN results.roof_solar s ON s.bid = b.bid
GROUP BY b.bid, b.bin, b.status;

-- faces with geometry for QGIS (id is unique: face_id <= 100)
CREATE OR REPLACE VIEW results.roof_solar_map AS
SELECT f.bid * 100 + f.face_id AS id,
       s.*,
       f.slope_deg,
       f.aspect_deg,
       f.area_m2,
       f.geom
FROM results.roof_solar s
JOIN geom.roof_faces f USING (bid, face_id);
