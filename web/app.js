/* Bronx Roofs & Trees
 * Two stacked, view-synced MapLibre maps:
 *   map-sun   (bottom)  tracts and roofs by solar, shade snapshots, neighbourhood groups
 *   map-trees (top)     tracts by canopy, canopy height, crowns; clipped by the swipe handle
 */
(function () {
  "use strict";

  const C = window.SITE_CONFIG;
  const $ = (id) => document.getElementById(id);
  const mapsEl = $("maps");
  if (!C) { notice("config.js not found (template: config.example.js)."); return; }

  const BASE = C.DATA_BASE.replace(/\/$/, "");
  const url = (f) => BASE + "/" + f;
  const pm = (f) => "pmtiles://" + url(f);
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const SUN_RAMP = ["#5b3a0a", "#92400e", "#d97706", "#ffb020", "#ffd27a"];
  const TREE_RAMP = ["#0e2a2a", "#065f46", "#059669", "#34d399", "#a7f3d0"];
  const NONE = "#2a3350";
  const PINK = "#f472b6";
  const GONE = "#cbd5e1";
  const GROUPS = {
    plant_first: { name: "Plant first", color: "#4ade80", ink: "#052e16" },
    coordinate: { name: "Coordinate", color: "#d946ef", ink: "#ffffff" },
    maintain: { name: "Maintain", color: "#64748b", ink: "#ffffff" },
    solar_first: { name: "Solar first", color: "#f59e0b", ink: "#1c1306" }
  };
  // matrix order: high need on top, high solar on the right
  const MATRIX = ["plant_first", "coordinate", "maintain", "solar_first"];
  // local sunrise and sunset (hours) on the two snapshot days
  const DAYLIGHT = { "06-21": [5.42, 20.52], "12-21": [7.28, 16.53] };
  const DAY_LABEL = { "06-21": "21 June", "12-21": "21 December" };

  // ---------- maps ----------
  const protocol = new pmtiles.Protocol();
  maplibregl.addProtocol("pmtiles", protocol.tile);

  const common = {
    style: C.BASEMAP, center: [-73.865, 40.85], zoom: 11, minZoom: 10, maxZoom: 18,
    attributionControl: false, dragRotate: false, pitchWithRotate: false, touchPitch: false
  };
  const sun = new maplibregl.Map({ container: "map-sun", ...common, hash: true });
  const trees = new maplibregl.Map({ container: "map-trees", ...common });
  [sun, trees].forEach((m) => m.touchZoomRotate.disableRotation());
  const sunReady = new Promise((res) => sun.once("load", () => res(sun)));
  const treesReady = new Promise((res) => trees.once("load", () => res(trees)));

  const keyOk = C.ESRI_API_KEY && !C.ESRI_API_KEY.startsWith("PASTE");
  const credits = [
    "LiDAR 2017: NOAA, NYS",
    "Buildings, street trees: NYC Open Data",
    "Census: U.S. Census Bureau"
  ];
  if (keyOk) credits.push("Satellite: Esri, Maxar, Earthstar Geographics");
  sun.addControl(new maplibregl.AttributionControl({ compact: true, customAttribution: credits.join(" | ") }), "bottom-right");
  sun.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
  sun.addControl(new maplibregl.ScaleControl({ unit: "metric" }), "bottom-left");
  // controls sit above the clipped top map
  mapsEl.appendChild(sun.getContainer().querySelector(".maplibregl-control-container"));
  // compact attribution opens on load and only folds on the first drag; start it folded (the (i) button opens it)
  const foldCredits = () => mapsEl.querySelectorAll(".maplibregl-ctrl-attrib.maplibregl-compact-show")
    .forEach((el) => el.classList.remove("maplibregl-compact-show"));
  sun.once("load", foldCredits);
  sun.once("idle", foldCredits);

  // two-way view sync; the flag stops feedback loops
  let syncing = false;
  function link(a, b) {
    a.on("move", () => {
      if (syncing) return;
      syncing = true;
      b.jumpTo({ center: a.getCenter(), zoom: a.getZoom(), bearing: 0, pitch: 0 });
      syncing = false;
    });
  }
  link(sun, trees);
  link(trees, sun);
  sun.on("error", (e) => console.warn("sun map:", e.error || e));
  trees.on("error", (e) => console.warn("trees map:", e.error || e));

  // basemap prep: hide its buildings, lift early labels (e.g. water names) to the top,
  // return the first road layer so our layers sit under roads and labels
  function firstLabel(m) {
    const layers = m.getStyle().layers;
    layers.filter((l) => l["source-layer"] === "building")
      .forEach((l) => m.setLayoutProperty(l.id, "visibility", "none"));
    const road = layers.find((l) => l["source-layer"] === "transportation");
    if (!road) return (layers.find((l) => l.type === "symbol") || {}).id;
    const ri = layers.indexOf(road);
    layers.slice(0, ri).filter((l) => l.type === "symbol").forEach((l) => m.moveLayer(l.id));
    roadStyle(m, false);
    return road.id;
  }

  // basemap road lines: faded on the vector basemap, hidden over satellite (names stay)
  function roadStyle(m, sat) {
    m.getStyle().layers
      .filter((l) => l["source-layer"] === "transportation" && l.type === "line")
      .forEach((l) => {
        m.setLayoutProperty(l.id, "visibility", sat ? "none" : "visible");
        if (!sat) m.setPaintProperty(l.id, "line-opacity", 0.4);
      });
  }

  // ---------- summary ----------
  const summary = fetch(url("summary.json")).then((r) => r.json());
  summary.then((s) => {
    $("st-gwh").textContent = Math.round(s.gwh_year).toLocaleString("en-US");
    $("st-canopy").textContent = Math.round(s.canopy_pct) + "%";
    $("st-conflict").textContent = Math.round(s.conflict_faces).toLocaleString("en-US");
    const [w, so, e, n] = s.bounds, pad = 0.08;
    [sun, trees].forEach((m) => m.setMaxBounds([[w - pad, so - pad], [e + pad, n + pad]]));
    if (!location.hash) sun.fitBounds([[w, so], [e, n]], { padding: 30, animate: false });
    buildMatrix(s.classes || {});
  }).catch((e) => console.warn("summary:", e));

  // ---------- tracts ----------
  const tracts = fetch(url("tracts.geojson")).then((r) => r.json());

  function quantiles(values, n) {
    const v = values.filter((x) => x != null && isFinite(x)).sort((a, b) => a - b);
    const out = [];
    for (let i = 1; i < n; i++) out.push(v[Math.floor((i * v.length) / n)]);
    // step expressions need strictly increasing stops
    return out.filter((x, i) => i === 0 || x > out[i - 1]);
  }
  function stepColor(prop, breaks, ramp) {
    const expr = ["step", ["coalesce", ["get", prop], -1], NONE, -0.5, ramp[0]];
    breaks.forEach((b, i) => expr.push(b, ramp[Math.min(i + 1, ramp.length - 1)]));
    return expr;
  }
  // tracts fade out as buildings appear
  const tractFade = ["interpolate", ["linear"], ["zoom"], 12.5, 0.75, 13.5, 0];

  // ---------- sun map layers ----------
  Promise.all([sunReady, tracts]).then(([m, g]) => {
    const before = firstLabel(m);
    m.addSource("tracts", { type: "geojson", data: g });
    m.addSource("outline", { type: "geojson", data: url("bronx.geojson") });
    m.addSource("roofs", { type: "vector", url: pm("roofs.pmtiles") });

    const solarBreaks = quantiles(g.features.map((f) => f.properties.solar), 5);
    const add = (layer) => m.addLayer(layer, before);
    add({ id: "tracts-solar", type: "fill", source: "tracts",
      paint: { "fill-color": stepColor("solar", solarBreaks, SUN_RAMP), "fill-opacity": tractFade } });
    add({ id: "tracts-class", type: "fill", source: "tracts", layout: { visibility: "none" },
      paint: {
        "fill-color": ["match", ["get", "cls"],
          ...Object.entries(GROUPS).flatMap(([k, v]) => [k, v.color]), NONE],
        "fill-opacity": 0.8
      } });
    add({ id: "tracts-line", type: "line", source: "tracts", layout: { visibility: "none" },
      paint: { "line-color": "#060b18", "line-width": 0.6 } });

    add({ id: "buildings", type: "fill", source: "roofs", "source-layer": "buildings",
      paint: { "fill-color": ["step", ["coalesce", ["get", "kwh_fp"], -1], NONE,
        0, SUN_RAMP[0], 40, SUN_RAMP[1], 80, SUN_RAMP[2], 120, SUN_RAMP[3], 160, SUN_RAMP[4]],
        "fill-opacity": 0.9 } });
    add({ id: "new-buildings", type: "fill", source: "roofs", "source-layer": "new",
      paint: { "fill-color": "#3a4466", "fill-opacity": 0.6 } });
    add({ id: "faces", type: "fill", source: "roofs", "source-layer": "faces",
      paint: { "fill-color": ["case", ["==", ["get", "cls"], 0],
        ["step", ["get", "kwh_m2"], SUN_RAMP[0], 900, SUN_RAMP[1], 1100, SUN_RAMP[2],
          1250, SUN_RAMP[3], 1350, SUN_RAMP[4]], NONE],
        "fill-opacity": 0.92 } });
    addShadeLayers(m, before);
    add({ id: "buildings-conflict", type: "line", source: "roofs", "source-layer": "buildings",
      filter: [">", ["get", "lvl"], 0], paint: { "line-color": PINK, "line-width": 1.5 } });
    add({ id: "faces-conflict", type: "line", source: "roofs", "source-layer": "faces",
      filter: [">", ["get", "lvl"], 0],
      paint: { "line-color": PINK, "line-width": ["match", ["get", "lvl"], 2, 2.5, 1.5] } });
    add({ id: "outline", type: "line", source: "outline",
      paint: { "line-color": "#c7cee3", "line-width": 1.2, "line-opacity": 0.7 } });
    breathe(m, ["buildings-conflict", "faces-conflict"]);
    addSatellite(m, "tracts-solar");
  }).catch((e) => console.warn("sun layers:", e));

  // ---------- trees map layers ----------
  Promise.all([treesReady, tracts]).then(([m, g]) => {
    const before = firstLabel(m);
    m.addSource("tracts", { type: "geojson", data: g });
    m.addSource("outline", { type: "geojson", data: url("bronx.geojson") });
    m.addSource("canopy", { type: "raster", url: pm("canopy.pmtiles"), tileSize: 256 });
    m.addSource("crowns", { type: "vector", url: pm("trees.pmtiles") });
    m.addSource("roofs", { type: "vector", url: pm("roofs.pmtiles") });

    const canopyBreaks = quantiles(g.features.map((f) => f.properties.canopy), 5);
    const add = (layer) => m.addLayer(layer, before);
    add({ id: "tracts-canopy", type: "fill", source: "tracts",
      paint: { "fill-color": stepColor("canopy", canopyBreaks, TREE_RAMP), "fill-opacity": tractFade } });
    add({ id: "canopy", type: "raster", source: "canopy",
      paint: { "raster-opacity": ["interpolate", ["linear"], ["zoom"], 11, 0.5, 14, 0.9] } });
    // faint building outlines only, so satellite roofs stay visible
    add({ id: "building-edges", type: "line", source: "roofs", "source-layer": "buildings", minzoom: 14,
      paint: { "line-color": "#c7cee3", "line-width": 0.6, "line-opacity": 0.35 } });
    add({ id: "crowns", type: "line", source: "crowns", "source-layer": "crowns",
      filter: ["!=", ["get", "role"], 2],
      paint: {
        "line-color": ["match", ["get", "role"], 3, PINK, "#d1fae5"],
        "line-width": ["match", ["get", "role"], 3, 2, 0.6],
        "line-opacity": ["match", ["get", "role"], 0, 0.5, 1]
      } });
    // likely removed since 2017; dasharray is not data-driven, hence a separate layer
    add({ id: "crowns-gone", type: "line", source: "crowns", "source-layer": "crowns",
      filter: ["==", ["get", "role"], 2],
      paint: { "line-color": GONE, "line-width": 1.5, "line-dasharray": [2, 1.5] } });
    add({ id: "links", type: "line", source: "crowns", "source-layer": "links",
      paint: { "line-color": PINK, "line-width": 2, "line-dasharray": [2, 1.5] } });
    add({ id: "outline", type: "line", source: "outline",
      paint: { "line-color": "#c7cee3", "line-width": 1.2, "line-opacity": 0.7 } });
    breathe(m, ["links"]);
    addSatellite(m, "tracts-canopy");
  }).catch((e) => console.warn("trees layers:", e));

  // conflict outlines pulse slowly
  function breathe(m, ids) {
    if (reduceMotion) return;
    let last = 0;
    const tick = (t) => {
      if (t - last > 90) {
        last = t;
        const o = 0.55 + 0.45 * Math.cos((t / 2400) * 2 * Math.PI);
        ids.forEach((id) => m.getLayer(id) && m.setPaintProperty(id, "line-opacity", o));
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  // ---------- satellite basemap ----------
  const satBtn = $("satellite");
  function addSatellite(m, beforeId) {
    if (!keyOk) return;
    const tile = C.ESRI_IMAGERY + "?token=" + encodeURIComponent(C.ESRI_API_KEY);
    m.addSource("satellite", { type: "raster", tiles: [tile], tileSize: 256, maxzoom: 19 });
    m.addLayer({ id: "satellite", type: "raster", source: "satellite", layout: { visibility: "none" } }, beforeId);
    satBtn.hidden = false;
  }
  satBtn.addEventListener("click", () => {
    const on = satBtn.getAttribute("aria-pressed") !== "true";
    satBtn.setAttribute("aria-pressed", String(on));
    [sun, trees].forEach((m) => {
      if (!m.getLayer("satellite")) return;
      m.setLayoutProperty("satellite", "visibility", on ? "visible" : "none");
      roadStyle(m, on);
    });
  });

  // ---------- canopy colour on/off ----------
  // off shows the basemap or satellite trees under the crown outlines
  const CANOPY_FILL = ["tracts-canopy", "canopy"];
  $("canopy-on").addEventListener("change", (e) => {
    const vis = e.target.checked ? "visible" : "none";
    treesReady.then((m) => CANOPY_FILL.forEach((id) => m.getLayer(id) && m.setLayoutProperty(id, "visibility", vis)));
  });

  // ---------- swipe ----------
  const handle = $("swipe-handle"), line = $("swipe-line");
  let pos = 0.5, dragging = false;
  function applySwipe() {
    trees.getContainer().style.clipPath = `inset(0 0 0 ${pos * 100}%)`;
    line.style.left = handle.style.left = pos * 100 + "%";
    mapsEl.style.setProperty("--split", pos * 100 + "%");
    // hide a side label when it no longer fits beside the split
    const w = mapsEl.clientWidth, x = pos * w;
    $("label-sun").classList.toggle("cramped", x < $("label-sun").offsetWidth + 24);
    $("label-trees").classList.toggle("cramped", w - x < $("label-trees").offsetWidth + 24);
  }
  // handle and the whole line are drag targets
  [handle, line].forEach((el) => {
    el.addEventListener("pointerdown", (e) => { dragging = true; el.setPointerCapture(e.pointerId); });
    el.addEventListener("pointermove", (e) => {
      if (!dragging) return;
      const r = mapsEl.getBoundingClientRect();
      pos = Math.min(0.98, Math.max(0.02, (e.clientX - r.left) / r.width));
      applySwipe();
    });
    el.addEventListener("pointerup", () => { dragging = false; });
  });
  window.addEventListener("resize", applySwipe);
  handle.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: -0.05, ArrowRight: 0.05 }[e.key];
    if (step) { pos = Math.min(0.98, Math.max(0.02, pos + step)); applySwipe(); e.preventDefault(); }
  });
  applySwipe();

  // ---------- sun dial ----------
  let snaps = {}, day = "06-21", idx = 0, playing = null;
  const shadeIds = [];

  function addShadeLayers(m, before) {
    fetch(url("shade/shade.json")).then((r) => r.json()).then((j) => {
      j.snapshots.forEach((s) => {
        (snaps[s.date] = snaps[s.date] || []).push(s);
        const id = "shade-" + s.id;
        m.addSource(id, { type: "raster", url: pm(s.file), tileSize: 256 });
        m.addLayer({ id, type: "raster", source: id, minzoom: j.minzoom || 13,
          paint: { "raster-opacity": 0, "raster-opacity-transition": { duration: reduceMotion ? 0 : 700 },
            "raster-fade-duration": 0 } }, m.getLayer("buildings-conflict") ? "buildings-conflict" : before);
        shadeIds.push(id);
      });
      Object.values(snaps).forEach((a) => a.sort((x, y) => x.time.localeCompare(y.time)));
      idx = Math.min(2, (snaps[day] || []).length - 1);
      updateDial();
    }).catch((e) => {
      console.warn("shade:", e);
      $("dial").hidden = true;
    });
  }

  const hourOf = (t) => { const [h, mi] = t.split(":").map(Number); return h + mi / 60; };
  function dialPoint(h, r) {
    const a = (h / 24) * 2 * Math.PI + Math.PI / 2;
    return [100 + r * Math.cos(a), 100 + r * Math.sin(a)];
  }

  function updateDial() {
    const list = snaps[day] || [];
    if (!list.length) return;
    idx = Math.max(0, Math.min(idx, list.length - 1));
    const s = list[idx];
    const h = hourOf(s.time);
    // shade layers crossfade
    shadeIds.forEach((id) => sun.setPaintProperty(id, "raster-opacity", id === "shade-" + s.id && view === "sun" ? 0.85 : 0));
    // dial face: arm drawn at noon (top), 15 degrees per hour
    $("dial-arm").style.transform = `rotate(${((h - 12) * 15).toFixed(1)}deg)`;
    const [r0, r1] = DAYLIGHT[day] || [6, 18];
    const [ax, ay] = dialPoint(r0, 84), [bx, by] = dialPoint(r1, 84);
    $("dial-day").setAttribute("d", `M${ax.toFixed(1)} ${ay.toFixed(1)} A84 84 0 ${r1 - r0 > 12 ? 1 : 0} 1 ${bx.toFixed(1)} ${by.toFixed(1)}`);
    const hh = Math.floor(h), mm = Math.round((h - hh) * 60);
    const label = (hh % 12 || 12) + ":" + String(mm).padStart(2, "0") + (hh < 12 ? " am" : " pm");
    $("dial-time").textContent = label;
    $("dial-date").textContent = DAY_LABEL[day] || day;
    $("dial-chip").textContent = label + " · " + (DAY_LABEL[day] || day);
    const range = $("hour");
    range.max = String(list.length - 1);
    range.value = String(idx);
    range.setAttribute("aria-valuetext", label + ", " + (DAY_LABEL[day] || day));
    $("day-jun").setAttribute("aria-pressed", String(day === "06-21"));
    $("day-dec").setAttribute("aria-pressed", String(day === "12-21"));
    dialNote();
  }

  function dialNote() {
    let msg = "";
    if (sun.getZoom() < 13) msg = "Zoom in to see shade move.";
    else if (day === "12-21") msg = "Bare branches in December let some light through.";
    $("dial-note").textContent = msg;
  }
  sun.on("zoomend", dialNote);

  $("hour").addEventListener("input", (e) => { idx = Number(e.target.value); updateDial(); });
  $("day-jun").addEventListener("click", () => { day = "06-21"; updateDial(); });
  $("day-dec").addEventListener("click", () => { day = "12-21"; updateDial(); });
  $("play").addEventListener("click", () => {
    if (playing) { stopPlay(); return; }
    $("play-icon").setAttribute("d", "M7 5h4v14H7zM13 5h4v14h-4z");
    $("play").setAttribute("aria-label", "Pause");
    playing = setInterval(() => {
      idx = (idx + 1) % (snaps[day] || [1]).length;
      updateDial();
    }, 1600);
  });
  function stopPlay() {
    clearInterval(playing);
    playing = null;
    $("play-icon").setAttribute("d", "M7 5l12 7-12 7z");
    $("play").setAttribute("aria-label", "Play the day");
  }

  // ---------- views ----------
  let view = "sun", group = null;
  const SUN_ONLY = ["tracts-solar", "buildings", "new-buildings", "faces", "buildings-conflict", "faces-conflict"];

  function setView(v) {
    view = v;
    const hoods = v === "hoods";
    $("tab-sun").setAttribute("aria-selected", String(!hoods));
    $("tab-hoods").setAttribute("aria-selected", String(hoods));
    $("legend-sun").hidden = hoods;
    $("legend-hoods").hidden = !hoods;
    [trees.getContainer(), line, handle, $("label-sun"), $("label-trees"), $("dial")].forEach((el) => { el.hidden = hoods; });
    if (hoods) stopPlay();
    sunReady.then((m) => {
      SUN_ONLY.forEach((id) => m.getLayer(id) && m.setLayoutProperty(id, "visibility", hoods ? "none" : "visible"));
      ["tracts-class", "tracts-line"].forEach((id) => m.getLayer(id) && m.setLayoutProperty(id, "visibility", hoods ? "visible" : "none"));
      updateDial();
    });
  }
  $("tab-sun").addEventListener("click", () => setView("sun"));
  $("tab-hoods").addEventListener("click", () => setView("hoods"));

  // 2 x 2 group matrix; clicking a group dims the others on the map
  function buildMatrix(classes) {
    const box = $("matrix");
    MATRIX.forEach((k) => {
      const g = GROUPS[k];
      const b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-pressed", "false");
      b.style.background = g.color;
      b.style.color = g.ink;
      const n = (classes[k] || {}).tracts;
      b.innerHTML = `<span>${g.name}</span><small>${n != null ? n + " tracts" : ""}</small>`;
      b.addEventListener("click", () => pickGroup(group === k ? null : k));
      box.appendChild(b);
    });
  }
  function pickGroup(k) {
    group = k;
    const box = $("matrix");
    box.classList.toggle("picking", !!k);
    [...box.children].forEach((b, i) => b.setAttribute("aria-pressed", String(MATRIX[i] === k)));
    sunReady.then((m) => {
      if (!m.getLayer("tracts-class")) return;
      m.setPaintProperty("tracts-class", "fill-opacity",
        k ? ["case", ["==", ["get", "cls"], k], 0.9, 0.15] : 0.8);
    });
  }

  // group definitions tooltip: toggle on the icon, close on outside click or Escape
  const tipBtn = $("groups-info-btn"), tip = $("groups-info");
  const setTip = (open) => { tip.hidden = !open; tipBtn.setAttribute("aria-expanded", String(open)); };
  tipBtn.addEventListener("click", (e) => { e.stopPropagation(); setTip(tip.hidden); });
  document.addEventListener("click", (e) => { if (!tip.hidden && !tip.contains(e.target)) setTip(false); });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") setTip(false); });

  // ---------- click cards ----------
  // EIA 2024: average New York residential customer, 571 kWh a month
  const HOME_KWH = 571 * 12;
  const FACE_REASON = { 1: "Faces north, so it gets too little sun for panels.",
    2: "Too small for panels.", 3: "Too steep for panels." };
  const ROLE_NOTE = { 3: "Shades a roof that gets good sun.",
    2: "Seen in 2017, likely gone by 2022.", 1: "A street tree." };
  const card = $("card");
  const fmt = (n) => Math.round(n).toLocaleString("en-US");

  function homes(kwh) {
    const n = kwh / HOME_KWH;
    if (!kwh || n < 1) return null;
    return "about " + fmt(n) + (n < 1.5 ? " home" : " homes");
  }
  function lossText(p) {
    if (p == null) return null;
    return p < 0.1 ? "none" : p.toFixed(1) + "%";
  }
  function tractName(geoid) {
    const t = Number(String(geoid).slice(-6)) / 100;
    return "Tract " + (Number.isInteger(t) ? t : t.toFixed(2));
  }

  function showCard(kicker, color, title, rows, note) {
    $("card-kicker").textContent = kicker;
    $("card-kicker").style.color = color;
    $("card-title").textContent = title;
    const dl = $("card-rows");
    dl.replaceChildren();
    rows.filter((r) => r[1] != null).forEach(([k, v]) => {
      const dt = document.createElement("dt"), dd = document.createElement("dd");
      dt.textContent = k;
      dd.textContent = v;
      dl.append(dt, dd);
    });
    $("card-note").textContent = note || "";
    card.hidden = false;
  }
  const hideCard = () => { card.hidden = true; };
  $("card-close").addEventListener("click", hideCard);
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") hideCard(); });

  function faceCard(p) {
    const building = p.b_kwh_y ? fmt(p.b_kwh_y) + " kWh" : null;
    if (p.cls !== 0) {
      showCard("Roof section", "var(--amber)", "Not suited to panels",
        [["Roof area", fmt(p.area) + " m²"], ["Whole building", building],
          ["Whole building powers", homes(p.b_kwh_y)]],
        FACE_REASON[p.cls]);
      return;
    }
    const note = p.lvl === 2 ? "Trees take a fifth or more of this roof's sun."
      : p.lvl === 1 ? "Trees take a tenth or more of this roof's sun." : "";
    showCard("Roof section", "var(--amber)", fmt(p.kwh_y) + " kWh a year",
      [["Sun per m²", fmt(p.kwh_m2) + " kWh"], ["Roof area", fmt(p.area) + " m²"],
        ["Lost to trees", lossText(p.loss)], ["Whole building", building],
        ["Whole building powers", homes(p.b_kwh_y)]],
      note);
  }
  function buildingCard(p) {
    if (!p.kwh_y) {
      showCard("Building", "var(--amber)", "No room for panels", [], "Zoom in to see each roof section.");
      return;
    }
    showCard("Building", "var(--amber)", fmt(p.kwh_y) + " kWh a year",
      [["Powers", homes(p.kwh_y)], ["Lost to trees", lossText(p.loss)]],
      p.lvl > 0 ? "Trees take a large share of sun on part of this roof." : "Zoom in to see each roof section.");
  }
  function tractCard(p) {
    const g = GROUPS[p.cls];
    showCard(g ? g.name : "Neighbourhood", g ? g.color : "var(--muted)", tractName(p.geoid),
      [["People", p.pop != null ? fmt(p.pop) : null],
        ["Tree canopy", p.canopy != null ? p.canopy.toFixed(0) + "%" : null],
        ["Heat risk (1–5)", p.hvi != null ? p.hvi.toFixed(1) : null],
        ["Median household income", p.income != null ? "$" + fmt(p.income) : null],
        ["Rooftop solar", p.solar != null ? fmt(p.solar) + " MWh per km²" : null],
        ["Roofs losing sun to trees", p.conflicts != null ? fmt(p.conflicts) : null]],
      g ? null : "Too few residents to rank.");
  }
  function crownCard(p) {
    const notes = [ROLE_NOTE[p.role]];
    if (p.main && p.role !== 3) notes.push("Casts most of the shade on a nearby roof.");
    showCard("Tree", "var(--mint)", "About " + p.h + " m tall", [], notes.filter(Boolean).join(" "));
  }

  // roof, building, then tract under the point
  function sunPick(point) {
    const ids = view === "hoods" ? ["tracts-class"]
      : ["faces", "new-buildings", "buildings"].concat(sun.getZoom() < 13 ? ["tracts-solar"] : []);
    const f = sun.queryRenderedFeatures(point, { layers: ids.filter((id) => sun.getLayer(id)) })[0];
    if (!f) { hideCard(); return false; }
    const id = f.layer.id;
    if (id === "faces") faceCard(f.properties);
    else if (id === "new-buildings") showCard("Building", "var(--muted)", "Built after 2017", [],
      "Not in the 2017 survey, so its roof was not measured.");
    else if (id === "buildings") buildingCard(f.properties);
    else tractCard(f.properties);
    return true;
  }
  sunReady.then((m) => {
    m.on("click", (e) => sunPick(e.point));
    m.on("mousemove", (e) => {
      const ids = (view === "hoods" ? ["tracts-class"] : ["faces", "buildings", "new-buildings"]).filter((id) => m.getLayer(id));
      m.getCanvas().style.cursor = m.queryRenderedFeatures(e.point, { layers: ids }).length ? "pointer" : "";
    });
  });
  treesReady.then((m) => {
    m.on("click", (e) => {
      const f = m.getLayer("crowns") && m.queryRenderedFeatures(e.point,
        { layers: ["crowns", "crowns-gone"].concat(m.getZoom() < 13 ? ["tracts-canopy"] : []) })[0];
      if (!f) { hideCard(); return; }
      if (f.layer.id !== "tracts-canopy") crownCard(f.properties);
      else tractCard(f.properties);
    });
  });

  // ---------- address search (NYC GeoSearch) ----------
  const q = $("q"), hits = $("hits");
  let timer = null, results = [], active = -1, pins = [];

  function renderHits() {
    hits.replaceChildren();
    if (!results.length) {
      const li = document.createElement("li");
      li.className = "empty";
      li.textContent = "No Bronx address found";
      hits.appendChild(li);
    }
    results.forEach((f, i) => {
      const li = document.createElement("li");
      li.setAttribute("role", "option");
      li.textContent = f.properties.label.replace(/, Bronx.*$/, "");
      li.setAttribute("aria-selected", String(i === active));
      li.addEventListener("mousedown", (e) => { e.preventDefault(); goTo(f); });
      hits.appendChild(li);
    });
    hits.hidden = false;
  }
  // pin belongs to the last picked address; any edit of the box drops it
  function clearPins() {
    pins.forEach((p) => p.remove());
    pins = [];
  }
  q.addEventListener("input", () => {
    clearTimeout(timer);
    clearPins();
    const text = q.value.trim();
    if (text.length < 3) { hits.hidden = true; return; }
    timer = setTimeout(() => {
      fetch("https://geosearch.planninglabs.nyc/v2/autocomplete?text=" + encodeURIComponent(text))
        .then((r) => r.json())
        .then((j) => {
          if (q.value.trim() !== text) return;
          results = (j.features || []).filter((f) => f.properties.borough === "Bronx").slice(0, 6);
          active = -1;
          renderHits();
        })
        .catch((e) => console.warn("geosearch:", e));
    }, 250);
  });
  q.addEventListener("keydown", (e) => {
    if (hits.hidden || !results.length) return;
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + results.length) % results.length;
      renderHits();
      e.preventDefault();
    } else if (e.key === "Enter") {
      goTo(results[Math.max(active, 0)]);
      e.preventDefault();
    } else if (e.key === "Escape") hits.hidden = true;
  });
  q.addEventListener("blur", () => { hits.hidden = true; });
  $("search").addEventListener("submit", (e) => e.preventDefault());

  function goTo(f) {
    const ll = f.geometry.coordinates;
    q.value = f.properties.label.replace(/, Bronx.*$/, "");
    hits.hidden = true;
    q.blur();
    setView("sun");
    setStop(null);
    // pin on both maps so it shows on either side of the swipe
    clearPins();
    pins = [sun, trees].map((m) => {
      const el = document.createElement("div");
      el.className = "pin";
      return new maplibregl.Marker({ element: el }).setLngLat(ll).addTo(m);
    });
    sun.flyTo({ center: ll, zoom: 17.5, duration: reduceMotion ? 0 : 1800 });
    sun.once("idle", () => sunPick(sun.project(ll)));
  }

  // ---------- guided stops ----------
  const STOPS = [
    { id: "all", name: "Whole Bronx", text: "" },
    { id: "fieldston", name: "Fieldston", center: [-73.9035, 40.893], zoom: 16, split: 0.5, copc: true,
      text: "Large houses under tall old trees. Many roofs here lose sun to their own trees." },
    { id: "hunts", name: "Hunts Point", center: [-73.879, 40.809], zoom: 15, split: 0.7,
      text: "Wide flat warehouse roofs with plenty of sun, and very few trees." },
    { id: "coop", name: "Co-op City", center: [-73.829, 40.874], zoom: 15, split: 0.5,
      text: "Tall towers and big flat roofs, with lawns and young trees between them." },
    { id: "vancortlandt", name: "Van Cortlandt Park", center: [-73.885, 40.8975], zoom: 14.5, split: 0.3,
      text: "Old forest with crowns over 35 m, among the tallest trees in the city." }
  ];
  const link3d = $("link-3d");
  // viewer.copc.io now redirects to Eptium
  link3d.href = "https://eptium.com/?copc=" + encodeURIComponent(url("showcase.copc.laz"));

  STOPS.forEach((s) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = s.name;
    b.dataset.stop = s.id;
    b.setAttribute("aria-pressed", "false");
    b.addEventListener("click", () => {
      setView("sun");
      hideCard();
      clearPins();
      q.value = "";
      setStop(s.id);
      const dur = reduceMotion ? 0 : 2200;
      if (!s.center) {
        summary.then((j) => {
          const [w, so, e, n] = j.bounds;
          sun.fitBounds([[w, so], [e, n]], { padding: 30, duration: dur });
        });
        return;
      }
      sun.flyTo({ center: s.center, zoom: s.zoom, duration: dur, essential: true });
      pos = s.split;
      applySwipe();
    });
    $("stop-list").appendChild(b);
  });
  function setStop(id) {
    const s = STOPS.find((x) => x.id === id);
    [...$("stop-list").children].forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.stop === id)));
    $("stop-text").textContent = s ? s.text : "";
    link3d.hidden = !(s && s.copc);
  }

  // ---------- about ----------
  const about = $("about");
  $("about-open").addEventListener("click", () => about.showModal());
  $("about-close").addEventListener("click", () => about.close());
  about.addEventListener("click", (e) => { if (e.target === about) about.close(); });

  // ---------- helpers ----------
  function notice(msg) {
    const d = document.createElement("div");
    d.textContent = msg;
    d.style.cssText = "position:absolute;left:50%;top:70px;transform:translateX(-50%);z-index:20;background:#5c1f1f;color:#fff;padding:10px 14px;border-radius:10px;font-size:14px;max-width:90%";
    mapsEl.appendChild(d);
  }
})();
