// Template for config.js (gitignored).
// The Esri key is client-side by design: scoped to Basemaps only and
// restricted to the site's HTTP referrers. Without a key the Satellite button is hidden.
window.SITE_CONFIG = {
  // Public base URL of the R2 folder holding the files from data/web
  DATA_BASE: "https://pub-8482edc687634c34b8d7dcae8683aef2.r2.dev/rooftree",

  // Vector basemap (no key)
  BASEMAP: "https://tiles.openfreemap.org/styles/dark",

  ESRI_API_KEY: "PASTE_YOUR_KEY_HERE",
  ESRI_IMAGERY: "https://ibasemaps-api.arcgis.com/arcgis/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
};
