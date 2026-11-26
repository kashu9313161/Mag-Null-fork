import * as Cesium from "cesium";

/** Static map layers for the Console tab, loaded from ui/public/.
 *
 *  india_boundary.geojson: Natural Earth v5.1.2 admin-0 country polygon for India
 *  from the India point-of-view dataset (ne_10m_admin_0_countries_ind), public
 *  domain. It follows India's official boundary; no default world border layer
 *  is used for India.
 *
 *  zones.geojson: ILLUSTRATIVE example zones using DGCA Digital Sky terms
 *  (RED no-fly, YELLOW permission needed, GREEN open). Not official data. */

export const ZONE_NOTE = "ILLUSTRATIVE — not official Digital Sky data";

/** Okabe-Ito colour-blind-safe colours, plus a distinct outline pattern per type
 *  so the zone type never depends on colour alone. */
export const ZONE_STYLE = {
  RED: { css: "#D55E00", label: "RED — no-fly", pattern: "striped fill, solid outline" },
  YELLOW: { css: "#F0E442", label: "YELLOW — permission needed", pattern: "long-dash outline" },
  GREEN: { css: "#009E73", label: "GREEN — open", pattern: "dotted outline" },
} as const;
export type ZoneType = keyof typeof ZONE_STYLE;

type Ring = [number, number][];
type Geom = { type: "Polygon"; coordinates: Ring[] } | { type: "MultiPolygon"; coordinates: Ring[][] };

const polygons = (g: Geom): Ring[][] => (g.type === "Polygon" ? [g.coordinates] : g.coordinates);
const cart = (ring: Ring) => Cesium.Cartesian3.fromDegreesArray(ring.flat());

/** India's boundary as outlines only (no fill), drawn above the base map. */
export async function loadIndiaBorder(ds: Cesium.CustomDataSource): Promise<void> {
  const fc = await (await fetch("/india_boundary.geojson")).json();
  for (const f of fc.features) {
    for (const poly of polygons(f.geometry)) {
      ds.entities.add({
        polyline: {
          positions: cart(poly[0]),
          width: 2.5,
          material: Cesium.Color.fromCssColorString("#ece8df").withAlpha(0.95),
        },
      });
    }
  }
}

function outline(type: ZoneType, color: Cesium.Color): Cesium.MaterialProperty {
  if (type === "RED") return new Cesium.ColorMaterialProperty(color);
  return new Cesium.PolylineDashMaterialProperty({
    color,
    dashLength: type === "YELLOW" ? 24 : 6, // long dashes vs dots
  });
}

/** Zones: translucent fill + typed outline + a label that repeats the disclaimer. */
export async function loadZones(ds: Cesium.CustomDataSource): Promise<void> {
  const fc = await (await fetch("/zones.geojson")).json();
  for (const f of fc.features) {
    const type = f.properties.zone_type as ZoneType;
    const style = ZONE_STYLE[type];
    if (!style) continue;
    const color = Cesium.Color.fromCssColorString(style.css);
    for (const poly of polygons(f.geometry)) {
      const [outer, ...holes] = poly;
      ds.entities.add({
        name: f.properties.name,
        polygon: {
          hierarchy: new Cesium.PolygonHierarchy(cart(outer), holes.map((h) => new Cesium.PolygonHierarchy(cart(h)))),
          material:
            type === "RED"
              ? new Cesium.StripeMaterialProperty({
                  evenColor: color.withAlpha(0.45),
                  oddColor: color.withAlpha(0.08),
                  repeat: 24,
                  orientation: Cesium.StripeOrientation.VERTICAL,
                })
              : color.withAlpha(0.18),
        },
      });
      for (const ring of poly) {
        ds.entities.add({
          polyline: { positions: [...cart(ring), cart(ring)[0]], width: 2.5, material: outline(type, color) },
        });
      }
      // Label at the centre, or on the north edge for a ring (its centre is a hole).
      const north = outer.reduce((a, p) => (p[1] > a[1] ? p : a), outer[0]);
      const lon = holes.length ? north[0] : outer.reduce((s, p) => s + p[0], 0) / outer.length;
      const lat = holes.length ? north[1] : outer.reduce((s, p) => s + p[1], 0) / outer.length;
      ds.entities.add({
        position: Cesium.Cartesian3.fromDegrees(lon, lat),
        label: {
          text: `${style.label}\n${ZONE_NOTE}`,
          font: "600 11px 'IBM Plex Mono', ui-monospace, monospace",
          fillColor: Cesium.Color.WHITE,
          showBackground: true,
          backgroundColor: Cesium.Color.BLACK.withAlpha(0.75),
          distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 250_000),
          disableDepthTestDistance: Number.POSITIVE_INFINITY,
        },
      });
    }
  }
}
