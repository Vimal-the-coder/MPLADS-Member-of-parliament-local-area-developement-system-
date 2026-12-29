# India-only GIS Monitoring

The dashboard now focuses ONLY on an India-wide GIS map.

- India-focused viewport and bounds.
- State monitoring markers.
- Optional state-level risk overlay using the existing `/api/stats/state-risk` endpoint.
- The base map still works if the API is unavailable.
- Leaflet.js + OpenStreetMap.
- No district geocoding and no project GPS coordinates are required.

For the SIH demo, describe it as:
"An India-wide GIS monitoring layer that visualizes MPLADS risk patterns geographically."
