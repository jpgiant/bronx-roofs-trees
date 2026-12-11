"""Command line entry point."""

from __future__ import annotations

import argparse
import sys

import psycopg

from rooftree import db
from rooftree.config import load_dotenv, load_settings

# kept here so `--help` works without importing geopandas
INGEST_STEPS = [
    "boundary",
    "tiles",
    "buildings",
    "structures",
    "trees",
    "tracts",
    "hvi",
    "weather",
    "naip",
    "landcover",
    "canopy2021",
]
EXPORT_STEPS = ["roofs", "trees", "canopy", "tracts", "summary", "showcase", "shade"]


def _conn_error(e: Exception) -> int:
    print(f"cannot connect to PostgreSQL: {e}".strip(), file=sys.stderr)
    print("check the server is running and PGPASSWORD is set in .env", file=sys.stderr)
    return 1


def _print_versions(info: dict) -> None:
    print(f"PostgreSQL {info['postgres']}, PostGIS {info['postgis']}, PROJ {info['proj']}")
    print(f"schemas: {', '.join(info['schemas']) or 'none'}")
    print(f"EPSG:6538 in spatial_ref_sys: {'yes' if info['srid_6538'] else 'NO'}")


def cmd_db_init(args, settings) -> int:
    try:
        info = db.init(settings.db)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except psycopg.errors.InsufficientPrivilege as e:
        print(f"permission denied: {e}".strip(), file=sys.stderr)
        print("user lacks CREATEDB; create the database as postgres", file=sys.stderr)
        return 1
    state = "created" if info["created"] else "already existed"
    print(f"database {db.conninfo(settings.db)['dbname']} {state}")
    _print_versions(info)
    return 0


def cmd_db_info(args, settings) -> int:
    try:
        with db.connect(settings.db) as con:
            info = db.versions(con)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except psycopg.errors.UndefinedFunction:
        print("PostGIS missing; run `rooftree db init`", file=sys.stderr)
        return 1
    _print_versions(info)
    return 0


def cmd_ingest(args, settings) -> int:
    from rooftree import ingest

    try:
        ingest.run(settings, args.only)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    return 0


def cmd_lidar(args, settings) -> int:
    from rooftree import ingest

    try:
        s = ingest.download_lidar(settings, args.limit, args.workers)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    print(
        f"tiles done: {s['done_total']} of {s['tiles']} "
        f"({s['done_now']} this run, {s.get('minutes', 0)} min)"
    )
    if s.get("failed"):
        print(f"failed: {len(s['failed'])} tiles; rerun `rooftree lidar` to retry them")
        return 1
    return 0


def cmd_grid_tiles(args, settings) -> int:
    from rooftree import grid

    try:
        s = grid.make_tiles(settings, args.limit, args.workers)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(
        f"grid tiles done: {s['done_total']} of {s['tiles']} "
        f"({s['done_now']} this run, {s['minutes']} min)"
    )
    if s["failed"]:
        print(f"failed: {len(s['failed'])} tiles (see results.grid_tiles.error)")
        return 1
    return 0


def cmd_grid_mosaic(args, settings) -> int:
    from rooftree import grid

    try:
        s = grid.make_mosaic(settings, keep_work=args.keep_work, reuse_fill=args.reuse_fill)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(
        f"land {s['land_km2']} km2: canopy {s['canopy_pct']}%, "
        f"buildings {s['building_pct']}% ({s['minutes']} min)"
    )
    return 0


def cmd_roofs(args, settings) -> int:
    from rooftree import roofs

    try:
        s = roofs.make_roofs(settings, args.limit, args.workers, args.restart)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    b = s["buildings"]
    print(
        f"roofs: {s['faces']:,} faces, {s['roof_km2']} km2 of roof, {s['flat_pct']}% flat, "
        f"median fit error {s['median_rmse_m']} m ({s['minutes']} min)"
    )
    print("buildings: " + ", ".join(f"{k} {v:,}" for k, v in sorted(b.items())))
    if s["failed"]:
        print(f"failed: {len(s['failed'])} tiles (see results.roof_tiles.error)")
        return 1
    return 0


def cmd_solar(args, settings) -> int:
    from rooftree import solar

    try:
        s = solar.make_solar(settings, args.limit, args.workers, args.restart)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(
        f"solar: {s['faces']:,} faces, {s['usable_faces']:,} usable "
        f"({s['usable_km2']} km2 panels), "
        f"{s['gwh_year']} GWh/yr with trees, {s['gwh_year_no_trees']} GWh/yr without "
        f"(tree loss {s['tree_loss_pct']}%) ({s['minutes']} min)"
    )
    print(
        f"median kWh/m2/yr: usable faces {s['median_kwh_m2']}, open sky {s['median_open_kwh_m2']} "
        f"(TMY GHI {s['ghi_year_kwh_m2']}); usable faces losing >= 10% to trees: "
        f"{s['faces_tree_loss_10pct']:,}"
    )
    if s["failed"]:
        print(f"failed: {len(s['failed'])} tiles (see results.solar_tiles.error)")
        return 1
    return 0


def cmd_trees(args, settings) -> int:
    from rooftree import trees

    try:
        s = trees.make_trees(settings, args.limit, args.workers, args.restart, args.stats_only)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    d, c, q = s["detection"], s["canopy"], s["equity"]
    print(
        f"trees: {s['trees']:,} treetops, mean height {s['mean_height_m']} m "
        f"({s['minutes']} min)"
    )
    print(
        f"street trees: {d['detected_pct']}% of {d['points']:,} points have a treetop within "
        f"{settings.trees.match_m:g} m ({', '.join(d['filters']) or 'no filters'})"
    )
    m = f"{settings.trees.match_m:g} m"
    print(
        f"  crown within {m}: {d['near_crown_pct']}%; inside a crown: {d['in_crown_pct']}%; "
        f"in a crown shared with another point: {d['shared_crown_pct']}% "
        f"({d['crowns_multi']:,} of {d['crowns_with_points']:,} crowns hold 2+ points)"
    )
    for k, (n, top, near, crown, shared) in d["by_dbh"].items():
        print(
            f"  {k}: {n:,} points, top {top}%, crown within {m} {near}%, "
            f"inside crown {crown}%, shared crown {shared}%"
        )
    print(f"canopy: {c['canopy_pct']}% of {c['land_km2']} km2 land in {c['tracts']} tracts")
    print(
        f"tracts: {q['ranked']} of {q['tracts']} ranked; canopy vs income rho "
        f"{q.get('rho_canopy_income')}, priority vs HVI rho {q.get('rho_priority_hvi')}, "
        f"top 20 by priority in HVI class 5: {q.get('top20_in_hvi5')} "
        f"({q.get('tracts_in_hvi5')} ranked tracts are class 5)"
    )
    if s["failed"]:
        print(f"failed: {len(s['failed'])} tiles (see results.tree_tiles.error)")
        return 1
    return 0


def cmd_conflict(args, settings) -> int:
    from rooftree import conflict

    try:
        s = conflict.make_conflict(settings)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    c, lk = settings.conflict, s["links"]
    print(
        f"conflict faces: {s['faces']:,} losing >= {c.conflict_loss_pct:g}% to trees, "
        f"{s['severe']:,} >= {c.severe_loss_pct:g}%; {s['mwh_lost']:,} MWh/yr lost "
        f"({s['minutes']} min)"
    )
    print(
        f"links: {lk['links']:,} of {lk['pairs']:,} treetop pairs within "
        f"{settings.solar.max_dist_m:g} m; faces with no linked crown: {s['faces_no_link']:,}"
    )
    print(
        f"shading crowns: {s['shading_crowns']:,} ({s['shading_street']:,} street trees, "
        f"{s['shading_removed']:,} removed by 2022); all removed crowns: {s['removed_crowns']:,}"
    )
    for k, v in s["by_class"].items():
        print(
            f"  {k}: {v['tracts']} tracts, {v['population']:,} people, "
            f"{v['conflict_faces']:,} conflict faces ({v['severe_faces']:,} severe), "
            f"{v['conflict_trees']:,} shading crowns ({v['main_shaders']:,} main), "
            f"{v['removed_trees']:,} removed ({v['removed_per_canopy_km2']} per km2 canopy), "
            f"{v['mwh_lost']:,} MWh/yr lost"
        )
    print(
        f"main shaders: {s['main_shaders']:,} crowns ({lk.get('main_links', 0):,} links; "
        f"{s['main_street']:,} street trees, {s['main_removed']:,} removed by 2022); "
        f"median share of a face's tree loss from its main shaders: "
        f"{lk.get('main_share_median')}"
    )
    g = s["need_gap"]
    print(
        f"removed crowns per km2 canopy: high need {g['rate_high']} ({g['tracts_high']} tracts), "
        f"low need {g['rate_low']} ({g['tracts_low']} tracts); ratio {g['ratio']}, "
        f"95% CI {g['ci95'][0]}-{g['ci95'][1]}, permutation p {g['p']} (n {g['n']:,})"
    )
    return 0


def cmd_export(args, settings) -> int:
    from rooftree import export

    try:
        s = export.make_export(settings, args.only)
    except psycopg.OperationalError as e:
        return _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return 1
    print(f"web files in {s['dir']}")
    for k in EXPORT_STEPS:
        if k in s:
            v = ", ".join(f"{a} {b:,}" if isinstance(b, int) else f"{a} {b}" for a, b in s[k].items())
            print(f"  {k}: {v}")
    return 0


def _ml_errors(fn):
    """Run fn() and turn connection and pipeline errors into exit codes."""
    try:
        return fn(), 0
    except psycopg.OperationalError as e:
        return None, _conn_error(e)
    except RuntimeError as e:
        print(e, file=sys.stderr)
        return None, 1


def cmd_ml_naip(args, settings) -> int:
    from rooftree import ml

    year = args.year or settings.ml.train_year
    s, rc = _ml_errors(lambda: ml.make_naip(settings, year, args.workers))
    if rc:
        return rc
    dates = " to ".join(s["dates"]) if s["dates"] else "unknown dates"
    print(
        f"naip {s['year']}: {s['tiles']} tiles ({s['downloaded_mb']:,} MB downloaded now), "
        f"{s['bands']} bands, {s['gsd_m']:g} m (source {s['source_gsd_m']:g} m, "
        f"{s['resampling']}), flown {dates} -> {s['file']} ({s['minutes']} min)"
    )
    return 0


def cmd_ml_labels(args, settings) -> int:
    from rooftree import ml

    s, rc = _ml_errors(lambda: ml.make_labels(settings))
    if rc:
        return rc
    print(
        f"labels: {s['cells']:,} cells, canopy {s['canopy_pct']}% of labelled cells, "
        f"ignored {s['ignore_pct']}% -> {s['file']} ({s['minutes']} min)"
    )
    for name, b in s["blocks"].items():
        print(f"  {name}: {b['blocks']} blocks, canopy {b['canopy_pct']}%")
    return 0


def cmd_ml_lc_check(args, settings) -> int:
    from rooftree import ml

    s, rc = _ml_errors(lambda: ml.make_lc_check(settings))
    if rc:
        return rc
    c = s["cells"]
    print(
        f"canopy on {s['land_km2']} km2 land: CHM {s['chm_canopy_pct']}%, "
        f"land cover {s['lc_canopy_pct']}% ({s['minutes']} min)"
    )
    print(
        f"  cells: IoU {c['iou']}%, precision {c['precision']}% (CHM canopy also in land cover), "
        f"recall {c['recall']}% (land cover canopy found by CHM), F1 {c['f1']}%"
    )
    print(
        f"  tracts: {s['tracts']}, r {s['tract_r']}, "
        f"mean absolute difference {s['tract_mean_abs_diff']} points"
    )
    return 0


def cmd_config(args, settings) -> int:
    print(settings.model_dump_json(indent=2))
    return 0


def _torch_missing() -> bool:
    import importlib.util

    mods = ("torch", "segmentation_models_pytorch")
    missing = [m for m in mods if not importlib.util.find_spec(m)]
    if missing:
        print(f"missing packages: {', '.join(missing)} (see README, Setup)", file=sys.stderr)
    return bool(missing)


def cmd_ml_train(args, settings) -> int:
    if _torch_missing():
        return 1
    from rooftree import unet

    s, rc = _ml_errors(lambda: unet.train(settings, args.epochs, args.batch))
    if rc:
        return rc
    print(
        f"train: {s['epochs_run']} epochs on {s['device']}, best epoch {s['best_epoch']} "
        f"(val IoU {s['val_iou']}% at 0.5) -> {s['model']} ({s['minutes']} min)"
    )
    print(f"  log: {s['log']}")
    return 0


def cmd_ml_predict(args, settings) -> int:
    if _torch_missing():
        return 1
    from rooftree import unet

    s, rc = _ml_errors(lambda: unet.predict(settings, args.year))
    if rc:
        return rc
    print(f"predict {s['year']}: {s['prob_file']} ({s['minutes']} min)")
    if s.get("canopy_file"):
        print(
            f"  canopy {s['canopy_pct']}% at threshold {s['threshold']:g} -> {s['canopy_file']}"
        )
    else:
        print("  no threshold yet: run `rooftree ml evaluate` for the 1/0 canopy map")
    return 0


def cmd_ml_evaluate(args, settings) -> int:
    if _torch_missing():
        return 1
    from rooftree import unet

    s, rc = _ml_errors(lambda: unet.evaluate(settings))
    if rc:
        return rc
    print(
        f"evaluate: {s['val_blocks']} val / {s['test_blocks']} test blocks; thresholds "
        f"U-Net {s['threshold']:g}, NDVI {s['ndvi_threshold']:g} "
        f"(picked on val, {s['threshold_method']}) ({s['minutes']} min)"
    )
    if s["stale_years"]:
        print(f"  calibration cleared for {', '.join(s['stale_years'])}: rerun `rooftree ml calibrate`")
    print(f"  {'model':<13}{'reference':<11}{'IoU':>6}{'prec':>7}{'recall':>8}{'F1':>7}")
    for r in s["scores"]:
        v = [str(r[k]) for k in ("iou", "precision", "recall", "f1")]
        print(f"  {r['model']:<13}{r['reference']:<11}{v[0]:>6}{v[1]:>7}{v[2]:>8}{v[3]:>7}")
    print(f"  canopy {s['canopy_pct']}% -> {s['canopy_file']}")
    return 0


def cmd_ml_change(args, settings) -> int:
    from rooftree import change

    s, rc = _ml_errors(lambda: change.make_change(settings))
    if rc:
        return rc
    y0, y1 = s["years"]
    print(
        f"change {y0}-{y1} on {s['land_km2']} km2: canopy {s['canopy0_pct']}% -> "
        f"{s['canopy1_pct']}% ({s['change_pts']:+} points) ({s['minutes']} min)"
    )
    print(
        f"  noise floor: stable forest lost {s['stable_forest_loss_pct']}%, stable open "
        f"gained {s['stable_open_gain_pct']}% -> {s['noise_pts']:+} points; "
        f"adjusted {s['adjusted_pts']:+} points"
    )
    print(f"  patches >= min size: lost {s['lost_km2']} km2, gained {s['gained_km2']} km2")
    print(
        f"  tracts: {s['tracts']}, beyond noise: {s['tracts_loss']} loss, "
        f"{s['tracts_gain']} gain; mean adjusted change top-20 priority "
        f"{s['top20_priority_adjusted_pts']} vs others {s['other_adjusted_pts']} points"
    )
    print(f"  -> {s['change_file']}\n  -> {s['share_file']}")
    return 0


def cmd_ml_points(args, settings) -> int:
    from rooftree import change

    if args.score:
        s, rc = _ml_errors(lambda: change.score_points(settings))
        if rc:
            return rc
        print(f"check points: {s['points']}")
        for k, v in s.items():
            if k.isdigit():
                print(
                    f"  {k}: {v['marked']} marked, agree {v['agree_pct']}%, IoU {v['iou']}%, "
                    f"precision {v['precision']}%, recall {v['recall']}%"
                )
        for k, v in s["change_confirmed"].items():
            print(f"  {k}: {v['marked']} marked both years, confirmed {v['confirmed_pct']}%")
        return 0
    s, rc = _ml_errors(lambda: change.make_points(settings))
    if rc:
        return rc
    print(f"points: {s['points']} {s['per_class']} -> {s['file']}")
    print("  mark truth0 (training year) and truth1 (apply year): 1 canopy, 0 not")
    return 0


def cmd_ml_ref(args, settings) -> int:
    from rooftree import change

    s, rc = _ml_errors(lambda: change.compare_ref(settings))
    if rc:
        return rc
    lv = s["level"]
    print(
        f"vs 2021 land cover on {s['land_km2']} km2: canopy model {s['model_canopy_pct']}% vs "
        f"reference {s['ref_canopy_2021_pct']}%; IoU {lv['iou']}%, precision "
        f"{lv['precision']}%, recall {lv['recall']}% ({s['minutes']} min)"
    )
    for k in ("loss", "gain"):
        v = s[k]
        print(
            f"  {k}: model {s['model_' + k + '_km2']} km2 vs reference 2017-2021 "
            f"{s['ref_' + k + '_km2']} km2; precision {v['precision']}%, recall {v['recall']}%"
        )
    return 0


def cmd_ml_calibrate(args, settings) -> int:
    from rooftree import change

    s, rc = _ml_errors(lambda: change.calibrate(settings, args.year, args.reset))
    if rc:
        return rc
    if s.get("reset"):
        print(f"calibrate {s['year']}: reset to threshold {s['threshold']:g}, "
              f"canopy {s['canopy_pct']}% -> {s['canopy_file']}")
        return 0
    print(
        f"calibrate {s['year']}: {s['points']} street trees, {s['radius_m']:g} m discs "
        f"({s['disc_km2']} km2) ({s['minutes']} min)"
    )
    print(
        f"  disc canopy: training year {s['disc_canopy_train_pct']}% at {s['threshold_train']:g}; "
        f"{s['year']} {s['disc_canopy_before_pct']}% at {s['threshold_before']:g} -> "
        f"{s['disc_canopy_after_pct']}% at {s['threshold']:g}"
    )
    print(
        f"  held-out half: training year {s['holdout_train_pct']}%, "
        f"{s['year']} {s['holdout_after_pct']}%"
    )
    print(f"  canopy {s['canopy_pct']}% -> {s['canopy_file']}")
    return 0


def cmd_ml_crowns(args, settings) -> int:
    from rooftree import change

    s, rc = _ml_errors(lambda: change.crown_change(settings, args.ref))
    if rc:
        return rc
    y0, y1 = s["years"]
    st, km = s["status"], s["km2"]
    print(
        f"crowns {y0}-{y1}: {s['crowns']} LiDAR crowns ({s['minutes']} min); kept {st['kept']}, "
        f"thinned {st['thinned']} ({km['thinned']} km2), possibly removed {st['possible']} "
        f"({km['possible']} km2), removed {st['removed']} ({km['removed']} km2), "
        f"not seen in {y0} {st['not_seen']}"
    )
    if "ref" in s:
        r = s["ref"]
        print(f"  vs reference 2017-2021: {r['ref_lost_crowns']} crowns mostly lost")
        for k, label in (("removed", "removed"), ("possible", "possibly removed"),
                         ("removed_or_possible", "removed + possible"),
                         ("any_flag", "+ thinned")):
            v = r[k]
            print(f"    {label:<20}{v['crowns']:>7} crowns, precision {v['precision']}%, "
                  f"recall {v['recall']}%")
        print(f"    kept crowns lost in reference {r['kept_ref_lost_pct']}%")
    print("  -> results.crown_change, view results.crown_change_map")
    return 0


def _crown_line(label, r):
    print(f"  {label:<14}removed {r['removed']:>6}, ref lost {r['ref_lost']:>6}; "
          f"precision {r['precision']}%, recall {r['recall']}%, F1 {r['f1']}%")


def cmd_ml_crowns_tune(args, settings) -> int:
    from rooftree import change

    s, rc = _ml_errors(lambda: change.tune_crowns(settings))
    if rc:
        return rc
    print(f"crowns-tune: {s['combinations']} rule sets; val {s['val_crowns']} crowns, "
          f"test {s['test_crowns']} crowns ({s['minutes']} min)")
    print(f"  current: {s['current']}")
    print(f"  best on val: {s['best']}")
    for r in s["top5_val_f1"]:
        print(f"    val F1 {r['f1']}%: area >= {r['min_area_m2']:g}, height >= "
              f"{r['min_height_m']:g}, seen >= {r['seen_min']:g}, removed <= {r['removed_max']:g}")
    _crown_line("val current", s["val_current"])
    _crown_line("val best", s["val_best"])
    _crown_line("test current", s["test_current"])
    _crown_line("test best", s["test_best"])
    print(f"  test: {s['test_ref_lost_outside_filter_pct']}% of reference-lost crowns are "
          "below the best size/height filter")
    print("  to use the best rules: set them in [change] (crown_min_area_m2, crown_min_height_m, "
          "crown_seen_min, crown_removed_max), then `rooftree ml crowns --ref`")
    return 0


def cmd_ml_crown_check(args, settings) -> int:
    from rooftree import change

    if args.score:
        s, rc = _ml_errors(lambda: change.score_crown_check(settings))
        if rc:
            return rc
        print(f"crown check: {s['crowns']} crowns")
        for k, label in (("removed", "removed"), ("possible", "possibly removed"), ("all", "all")):
            v = s[k]
            print(f"  {label:<17}{v['marked']:>4} marked, {v['gone']:>4} gone; precision "
                  f"{v['precision']}% (+/- {v['margin_95']} at 95%)")
        return 0
    s, rc = _ml_errors(lambda: change.make_crown_check(settings))
    if rc:
        return rc
    print(f"crown check: {s['crowns']} crowns ({s['per_level']} per level, of "
          f"{s['totals']}) -> {s['file']}")
    print("  mark truth: 1 tree gone in the apply year, 0 still there; then --score")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rooftree", description="Bronx rooftop solar and trees")
    sub = p.add_subparsers(dest="command", required=True)

    p_db = sub.add_parser("db", help="database setup")
    db_sub = p_db.add_subparsers(dest="db_command", required=True)
    db_sub.add_parser("init", help="create database, PostGIS and schemas").set_defaults(
        func=cmd_db_init
    )
    db_sub.add_parser("info", help="show server and extension versions").set_defaults(
        func=cmd_db_info
    )

    p_in = sub.add_parser("ingest", help="download sources and load raw tables")
    p_in.add_argument(
        "--only", nargs="+", choices=INGEST_STEPS, help="run these steps only, in the given order"
    )
    p_in.set_defaults(func=cmd_ingest)

    p_li = sub.add_parser("lidar", help="download LiDAR tiles (COPC) and record their stats")
    p_li.add_argument("--limit", type=int, help="fetch at most this many tiles")
    p_li.add_argument("--workers", type=int, help="parallel downloads; default from settings")
    p_li.set_defaults(func=cmd_lidar)

    p_gr = sub.add_parser("grid", help="DTM, DSM, nDSM and CHM rasters")
    gr_sub = p_gr.add_subparsers(dest="grid_command", required=True)
    p_gt = gr_sub.add_parser("tiles", help="per-tile rasters from the LiDAR files")
    p_gt.add_argument("--limit", type=int, help="build at most this many tiles")
    p_gt.add_argument("--workers", type=int, help="parallel processes; default from settings")
    p_gt.set_defaults(func=cmd_grid_tiles)
    p_gm = gr_sub.add_parser("mosaic", help="fill gaps, derive nDSM and CHM, write COGs")
    p_gm.add_argument("--keep-work", action="store_true", help="keep intermediate rasters")
    p_gm.add_argument(
        "--reuse-fill", action="store_true", help="reuse filled DTM/DSM kept by --keep-work"
    )
    p_gm.set_defaults(func=cmd_grid_mosaic)

    p_rf = sub.add_parser("roofs", help="roof faces per building from the DSM")
    p_rf.add_argument("--limit", type=int, help="process at most this many tiles")
    p_rf.add_argument("--workers", type=int, help="parallel processes; default from settings")
    p_rf.add_argument("--restart", action="store_true", help="clear earlier results first")
    p_rf.set_defaults(func=cmd_roofs)

    p_so = sub.add_parser("solar", help="yearly solar energy per roof face, with and without trees")
    p_so.add_argument("--limit", type=int, help="process at most this many tiles")
    p_so.add_argument("--workers", type=int, help="parallel processes; default from settings")
    p_so.add_argument("--restart", action="store_true", help="clear earlier results first")
    p_so.set_defaults(func=cmd_solar)

    p_tr = sub.add_parser("trees", help="treetops, crowns and canopy equity per tract")
    p_tr.add_argument("--limit", type=int, help="process at most this many tiles")
    p_tr.add_argument("--workers", type=int, help="parallel processes; default from settings")
    p_tr.add_argument("--restart", action="store_true", help="clear earlier crowns first")
    p_tr.add_argument(
        "--stats-only", action="store_true", help="skip crowns; rebuild the tract tables only"
    )
    p_tr.set_defaults(func=cmd_trees)

    sub.add_parser(
        "conflict", help="trees shading good solar roofs; tract classes for planting and solar"
    ).set_defaults(func=cmd_conflict)

    p_ex = sub.add_parser("export", help="web files: PMTiles, GeoJSON, summary, LiDAR showcase")
    p_ex.add_argument(
        "--only", nargs="+", choices=EXPORT_STEPS, help="run these steps only (default: all)"
    )
    p_ex.set_defaults(func=cmd_export)

    p_ml = sub.add_parser("ml", help="canopy model: NAIP, labels, checks, U-Net")
    ml_sub = p_ml.add_subparsers(dest="ml_command", required=True)
    p_mn = ml_sub.add_parser("naip", help="download one NAIP year and warp it to the project grid")
    p_mn.add_argument("--year", type=int, help="NAIP year; default the training year")
    p_mn.add_argument("--workers", type=int, help="parallel downloads; default from settings")
    p_mn.set_defaults(func=cmd_ml_naip)
    ml_sub.add_parser(
        "labels", help="LiDAR canopy labels on the NAIP grid and train/val/test blocks"
    ).set_defaults(func=cmd_ml_labels)
    ml_sub.add_parser(
        "lc-check", help="CHM canopy vs NYC 2017 land cover, per cell and per tract"
    ).set_defaults(func=cmd_ml_lc_check)
    p_mt = ml_sub.add_parser("train", help="train the U-Net on the train blocks")
    p_mt.add_argument("--epochs", type=int, help="maximum epochs; default from settings")
    p_mt.add_argument("--batch", type=int, help="chips per batch; default from settings")
    p_mt.set_defaults(func=cmd_ml_train)
    p_mp = ml_sub.add_parser("predict", help="canopy probability for one NAIP year")
    p_mp.add_argument("--year", type=int, help="NAIP year; default the training year")
    p_mp.set_defaults(func=cmd_ml_predict)
    ml_sub.add_parser(
        "evaluate", help="thresholds on val, scores on test vs labels and land cover"
    ).set_defaults(func=cmd_ml_evaluate)
    ml_sub.add_parser(
        "change", help="canopy change per cell and tract between the two U-Net maps"
    ).set_defaults(func=cmd_ml_change)
    p_mc = ml_sub.add_parser(
        "calibrate", help="apply-year threshold matched on street trees present in both years"
    )
    p_mc.add_argument("--year", type=int, help="NAIP year; default the apply year")
    p_mc.add_argument("--reset", action="store_true", help="back to the val threshold")
    p_mc.set_defaults(func=cmd_ml_calibrate)
    p_mcr = ml_sub.add_parser("crowns", help="per LiDAR crown: kept, thinned or removed")
    p_mcr.add_argument("--ref", action="store_true",
                       help="also check against the 2017-2021 reference loss (slower)")
    p_mcr.set_defaults(func=cmd_ml_crowns)
    ml_sub.add_parser(
        "crowns-tune", help="crown rules picked on val blocks, scored on test blocks"
    ).set_defaults(func=cmd_ml_crowns_tune)
    p_mcc = ml_sub.add_parser("crown-check", help="removed crowns for marking in QGIS")
    p_mcc.add_argument("--score", action="store_true", help="score the marked crowns")
    p_mcc.set_defaults(func=cmd_ml_crown_check)
    p_mpt = ml_sub.add_parser("points", help="check points for marking in QGIS")
    p_mpt.add_argument("--score", action="store_true", help="score the marked points")
    p_mpt.set_defaults(func=cmd_ml_points)
    ml_sub.add_parser(
        "ref", help="apply-year map and change vs the 2021 NYC land cover and change"
    ).set_defaults(func=cmd_ml_ref)

    sub.add_parser("config", help="print resolved settings").set_defaults(func=cmd_config)
    return p


def main(argv: list[str] | None = None) -> int:
    load_dotenv()  # credentials from .env
    args = build_parser().parse_args(argv)
    settings = load_settings()
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())
