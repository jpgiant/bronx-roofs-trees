-- Roof faces from the DSM. Safe to run more than once.
CREATE TABLE IF NOT EXISTS geom.roof_faces (
    bid         integer NOT NULL,          -- raw.buildings.bid
    face_id     integer NOT NULL,          -- 1 = largest face of the building
    bin         text,                      -- NYC building identification number
    n_cells     integer,
    area_m2     double precision,          -- map (flat) area
    surface_m2  double precision,          -- area along the slope
    slope_deg   double precision,
    aspect_deg  double precision,          -- downhill direction, clockwise from north; NULL when flat
    height_m    double precision,          -- mean height above ground
    elev_m      double precision,          -- mean roof elevation, NAVD88
    rmse_m      double precision,          -- plane fit error
    geom        geometry(MultiPolygon, 6538),
    PRIMARY KEY (bid, face_id)
);
CREATE INDEX IF NOT EXISTS roof_faces_gix ON geom.roof_faces USING gist (geom);

CREATE TABLE IF NOT EXISTS results.roof_buildings (
    bid         integer PRIMARY KEY,
    bin         text,
    roof_cells  integer,                   -- cells kept after the inset and filters
    faces       integer,
    status      text,                      -- faces | small | no_roof | no_plane | after_survey
    done_at     timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS results.roof_tiles (
    tile_id     text PRIMARY KEY,
    buildings   integer,
    faces       integer,
    seconds     double precision,
    error       text,                      -- NULL when the tile finished
    done_at     timestamptz NOT NULL DEFAULT now()
);
