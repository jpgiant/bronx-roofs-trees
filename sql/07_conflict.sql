-- Trees shading good solar roofs. Safe to run more than once.

-- usable faces losing at least conflict_loss_pct of yearly sun to trees
CREATE TABLE IF NOT EXISTS results.conflict_faces (
    bid           integer NOT NULL,
    face_id       integer NOT NULL,
    level         text,                    -- conflict | severe
    tree_loss_pct double precision,
    kwh_lost      double precision,        -- kwh_year_no_trees - kwh_year
    links         integer,                 -- crowns linked to the face
    PRIMARY KEY (bid, face_id)
);

-- crown that can shade a conflict face
CREATE TABLE IF NOT EXISTS results.shade_links (
    bid         integer NOT NULL,
    face_id     integer NOT NULL,
    tree_id     text NOT NULL,             -- geom.crowns key
    level       text,
    dist_m      double precision,          -- face edge to treetop
    bearing_deg double precision,          -- face to treetop, clockwise from north; NULL over the face
    rise_m      double precision,          -- treetop above the mean roof elevation
    share       double precision,          -- rough share of the face's tree loss (sums to 1 per face)
    kwh_lost    double precision,
    PRIMARY KEY (bid, face_id, tree_id)
);
-- largest share per face, or share >= main_min_share
ALTER TABLE results.shade_links ADD COLUMN IF NOT EXISTS main boolean;
CREATE INDEX IF NOT EXISTS shade_links_tree ON results.shade_links (tree_id);

-- one row per crown
CREATE TABLE IF NOT EXISTS results.crown_role (
    tree_id       text PRIMARY KEY,
    height_m      double precision,
    area_m2       double precision,
    shades_solar  boolean,                 -- linked to a conflict face
    shades_severe boolean,                 -- linked to a severe face
    kwh_lost      double precision,        -- sum of link shares
    removed       boolean,                 -- removed by 2022 (results.crown_change)
    change_status text,
    street_tree   boolean,                 -- holds a NYC Parks street-tree point
    role          text                     -- shades_solar | removed | street_tree | other
);
ALTER TABLE results.crown_role ADD COLUMN IF NOT EXISTS main_shader boolean;

-- views are dropped first: their column lists follow the tables
DROP VIEW IF EXISTS results.conflict_faces_map;
DROP VIEW IF EXISTS results.shade_links_map;
DROP VIEW IF EXISTS results.crown_role_map;

CREATE OR REPLACE VIEW results.conflict_faces_map AS
SELECT f.bid * 100 + f.face_id AS id, c.*, f.slope_deg, f.aspect_deg, f.area_m2, f.geom
FROM results.conflict_faces c JOIN geom.roof_faces f USING (bid, face_id);

CREATE OR REPLACE VIEW results.shade_links_map AS
SELECT row_number() OVER (ORDER BY l.bid, l.face_id, l.tree_id) AS id, l.*,
       ST_MakeLine(ST_ClosestPoint(f.geom, t.geom), t.geom)::geometry(LineString, 6538) AS geom
FROM results.shade_links l
JOIN geom.roof_faces f USING (bid, face_id)
JOIN geom.treetops t USING (tree_id);

CREATE OR REPLACE VIEW results.crown_role_map AS
SELECT r.*, c.geom
FROM results.crown_role r JOIN geom.crowns c USING (tree_id);
-- results.tract_conflict is rebuilt by `rooftree conflict` (reads results.tract_stats)
