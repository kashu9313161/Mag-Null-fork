import { memo, useEffect, useRef, useState } from "react";
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import type { Config, Coverage, TruthTrack } from "../types";
import type { WatchCentre } from "../useWatchCentre";
import { circlePoints } from "./geo";
import { loadIndiaBorder, loadZones, ZONE_NOTE, ZONE_STYLE, type ZoneType } from "./mapLayers";

const ION_TOKEN = import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined;
const TRAIL_POINTS = 90; // ~9 s at 10 Hz
const WATCH_RADIUS_M = 6000; // fixed display area on Live RF, NOT a detection range
// Whole country framed on the Console tab (lon/lat degrees, with a small margin).
const INDIA_VIEW = Cesium.Rectangle.fromDegrees(67.5, 5.5, 98.0, 37.5);

interface Props {
  config: Config | null;
  /** Simulator truth tracks (only passed while the evaluation overlay is on), else null. */
  truthTracks: TruthTrack[] | null;
  /** The current source is the simulator. */
  simulated: boolean;
  /** Free-space coverage ESTIMATE to draw (Live RF page), or null. */
  coverage?: Coverage | null;
  /** Which tab is showing: the Console frames India, Live RF frames the watch area. */
  page: "console" | "live";
  /** Centre of the 6 km watch area (browser location or sensor site). */
  watch?: WatchCentre | null;
  /** Simulator only: draw truth tracks (evaluation overlay on). Off by default. */
  showTruth?: boolean;
  /** Contacts currently heard; for real / replayed RF a ring pulses at the sensor. */
  heard?: number;
  className?: string;
}

/** 3D globe.
 *  Console: whole Earth -> fly to India; India border (Natural Earth, India point of
 *  view) and ILLUSTRATIVE Digital Sky-style zones, with a legend and toggles.
 *  Live RF: a fixed 6 km watch area (outside dimmed) and the coverage ESTIMATE.
 *  Both: sensor site and, for the simulator only, SIMULATION-TRUTH markers.
 *  No ion token -> OpenStreetMap imagery on the plain ellipsoid.
 *  Token set     -> Cesium World Terrain + OSM 3D buildings. */
// Memoised: a new WebSocket frame no longer re-renders the globe; it re-renders
// only when one of its own props changes.
export const Globe = memo(function Globe({ config, truthTracks, simulated, coverage = null, page, watch = null, showTruth = false,
  heard = 0, className = "" }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<Cesium.Viewer | null>(null);
  const groundRef = useRef(0); // terrain height at the site (0 on the ellipsoid)
  type TruthMarker = { entity: Cesium.Entity; line: Cesium.Entity; trail: Cesium.Cartesian3[] };
  const truth = useRef(new Map<string, TruthMarker>()); // simulator-truth markers per emitter
  const overlay = useRef<Cesium.CustomDataSource | null>(null); // coverage, survives removeAll()
  const layers = useRef<{
    india: Cesium.CustomDataSource;
    zones: Cesium.CustomDataSource;
    watch: Cesium.CustomDataSource;
  } | null>(null);
  const [showBorder, setShowBorder] = useState(true);
  const [showZones, setShowZones] = useState(true);
  const [ready, setReady] = useState(false);
  const pulse = useRef<Cesium.CustomDataSource | null>(null);

  // Create the viewer once.
  useEffect(() => {
    if (!host.current) return;
    if (ION_TOKEN) Cesium.Ion.defaultAccessToken = ION_TOKEN;

    const osm = new Cesium.ImageryLayer(
      new Cesium.OpenStreetMapImageryProvider({ url: "https://tile.openstreetmap.org/" }),
    );
    // Dim and desaturate the street map so the overlays carry the contrast.
    osm.brightness = 0.55;
    osm.saturation = 0.15;
    osm.contrast = 1.25;

    const viewer = new Cesium.Viewer(host.current, {
      baseLayer: osm,
      terrainProvider: new Cesium.EllipsoidTerrainProvider(),
      baseLayerPicker: false,
      geocoder: false, // the default geocoder needs ion
      homeButton: false,
      sceneModePicker: false,
      navigationHelpButton: false,
      animation: false,
      timeline: false,
      fullscreenButton: false,
      infoBox: false,
      selectionIndicator: false,
      // Draw only when something changed (camera move, entity update, tile load)
      // instead of every display refresh. This was the largest steady CPU/GPU cost.
      requestRenderMode: true,
      maximumRenderTimeChange: Infinity,
    });
    viewer.scene.backgroundColor = Cesium.Color.BLACK;
    viewer.scene.globe.baseColor = Cesium.Color.BLACK;
    viewerRef.current = viewer;
    viewer.clock.shouldAnimate = true; // drives the time-based ring pulse
    overlay.current = new Cesium.CustomDataSource("coverage");
    viewer.dataSources.add(overlay.current);
    layers.current = {
      india: new Cesium.CustomDataSource("india-border"),
      zones: new Cesium.CustomDataSource("zones"),
      watch: new Cesium.CustomDataSource("watch-area"),
    };
    for (const ds of Object.values(layers.current)) viewer.dataSources.add(ds);
    pulse.current = new Cesium.CustomDataSource("heard-pulse");
    viewer.dataSources.add(pulse.current);
    const redraw = () => !viewer.isDestroyed() && viewer.scene.requestRender();
    loadIndiaBorder(layers.current.india).then(redraw).catch((e) => console.error("India border:", e));
    loadZones(layers.current.zones).then(redraw).catch((e) => console.error("zones:", e));
    // Start on the whole Earth; the camera effect below then flies in.
    viewer.camera.setView({ destination: Cesium.Cartesian3.fromDegrees(80, 20, 22_000_000) });
    setReady(true);

    if (ION_TOKEN) {
      Cesium.createWorldTerrainAsync().then((terrain) => {
        if (viewer.isDestroyed()) return;
        viewer.terrainProvider = terrain;
      });
      Cesium.createOsmBuildingsAsync().then((buildings) => {
        if (!viewer.isDestroyed()) viewer.scene.primitives.add(buildings);
      });
    }

    return () => {
      viewer.destroy();
      viewerRef.current = null;
      overlay.current = null;
      layers.current = null;
      truth.current.clear();
      setReady(false);
    };
  }, []);

  // Place the sensor once the site is known.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !config) return;
    const { lat, lon } = config.site;
    let cancelled = false;

    const place = (ground: number) => {
      if (cancelled || viewer.isDestroyed()) return;
      groundRef.current = ground;
      viewer.entities.removeAll();

      viewer.entities.add({
        position: Cesium.Cartesian3.fromDegrees(lon, lat, ground),
        point: { pixelSize: 10, color: Cesium.Color.WHITE, outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
        label: {
          text: `SENSOR SITE\n${lat.toFixed(4)}°, ${lon.toFixed(4)}°`,
          font: "600 13px 'IBM Plex Mono', ui-monospace, monospace",
          fillColor: Cesium.Color.WHITE,
          showBackground: true,
          backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
          pixelOffset: new Cesium.Cartesian2(0, -28),
          verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
          distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 400_000),
        },
      });

      truth.current.clear(); // truth markers are created lazily per emitter
    };

    if (ION_TOKEN) {
      // Heights from the API are above mean sea level; anchor them to the
      // terrain height at the site so the drone sits at the right height AGL.
      Cesium.createWorldTerrainAsync()
        .then((t) => Cesium.sampleTerrainMostDetailed(t, [Cesium.Cartographic.fromDegrees(lon, lat)]))
        .then(([c]) => place(c.height ?? 0))
        .catch(() => place(0));
    } else {
      place(0);
    }
    return () => {
      cancelled = true;
    };
  }, [config]);

  // Move the simulator-truth markers on every frame (none for real or recorded RF).
  // These are SIMULATION TRUTH from magnull.eval, never an RF position estimate.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !config) return;
    // Truth tracks only when the evaluation overlay is on (P6): never by default.
    const tracks = showTruth ? truthTracks ?? [] : [];
    const seen = new Set<string>();
    const amber = Cesium.Color.fromCssColorString("#f5a524");
    for (const t of tracks) {
      seen.add(t.emitter_id);
      const p = t.position;
      const pos = Cesium.Cartesian3.fromDegrees(p.lon, p.lat, groundRef.current + (p.alt_m - config.site.alt_m));
      let m = truth.current.get(t.emitter_id);
      if (!m) {
        const trailPts: Cesium.Cartesian3[] = [];
        const entity = viewer.entities.add({
          position: new Cesium.ConstantPositionProperty(pos),
          point: { pixelSize: 10, color: amber, outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
          label: {
            text: `SIMULATION TRUTH · ${t.emitter_id}\nNOT RF GEOLOCATION`,
            font: "600 11px 'IBM Plex Mono', ui-monospace, monospace",
            fillColor: amber,
            showBackground: true,
            backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
            pixelOffset: new Cesium.Cartesian2(0, -24),
            verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
            distanceDisplayCondition: new Cesium.DistanceDisplayCondition(0, 120_000),
          },
        });
        const line = viewer.entities.add({
          polyline: { positions: new Cesium.CallbackProperty(() => m!.trail, false), width: 2, material: amber.withAlpha(0.5) },
        });
        m = { entity, line, trail: trailPts };
        truth.current.set(t.emitter_id, m);
      }
      (m.entity.position as Cesium.ConstantPositionProperty).setValue(pos);
      m.trail = [...m.trail, pos].slice(-TRAIL_POINTS);
      m.entity.show = m.line.show = true;
    }
    for (const [id, m] of truth.current) {
      if (!seen.has(id)) {
        m.entity.show = m.line.show = false;
        m.trail = [];
      }
    }
  }, [truthTracks, config, showTruth]);

  // Real / replayed RF: one receiver cannot locate anything, so heard contacts are
  // shown only as a ring pulsing at the sensor, labelled "position unknown".
  const realSource = !!config && config.source !== "simulator";
  useEffect(() => {
    const ds = pulse.current;
    if (!ds) return;
    ds.entities.removeAll();
    if (!config || !realSource || heard === 0) return;
    const { lat, lon } = config.site;
    const centre = Cesium.Cartesian3.fromDegrees(lon, lat);
    // Both radii must be equal: derive them from the frame time Cesium passes to
    // every callback in the same frame (a wall clock read twice could differ).
    const phase = (t?: Cesium.JulianDate) => ((t ? t.secondsOfDay : 0) % 2) / 2;
    const cyan = Cesium.Color.fromCssColorString("#22d3ee");
    ds.entities.add({
      position: centre,
      ellipse: {
        semiMajorAxis: new Cesium.CallbackProperty((t) => 400 + 2600 * phase(t), false),
        semiMinorAxis: new Cesium.CallbackProperty((t) => 400 + 2600 * phase(t), false),
        material: new Cesium.ColorMaterialProperty(
          new Cesium.CallbackProperty((t) => cyan.withAlpha(0.35 * (1 - phase(t))), false)),
      },
      label: {
        text: `${heard} contact${heard === 1 ? "" : "s"} heard\nposition unknown — single sensor`,
        font: "600 12px 'IBM Plex Mono', ui-monospace, monospace",
        fillColor: cyan,
        showBackground: true,
        backgroundColor: Cesium.Color.BLACK.withAlpha(0.75),
        pixelOffset: new Cesium.Cartesian2(0, 30),
        verticalOrigin: Cesium.VerticalOrigin.TOP,
        disableDepthTestDistance: Number.POSITIVE_INFINITY,
      },
    });
    // The pulse is animated, so it needs redraws while it is shown (15 per second,
    // not one per display refresh).
    const viewer = viewerRef.current;
    const timer = window.setInterval(() => viewer && !viewer.isDestroyed() && viewer.scene.requestRender(), 66);
    return () => window.clearInterval(timer);
  }, [config, realSource, heard, ready]);

  // Coverage ESTIMATE: soft filled area out to the computed range. Drawn around the
  // watch centre; the range comes from the backend link budget. Separate from the
  // fixed 6 km watch area. Deliberately plain: no crosshairs, no sectors.
  useEffect(() => {
    const ds = overlay.current;
    if (!ds) return;
    ds.entities.removeAll();
    if (!coverage) return;
    const { lat, lon } = watch ?? coverage.site;
    const cyan = Cesium.Color.fromCssColorString("#7dd3e8");
    const area = circlePoints(lat, lon, coverage.range_m).map(([la, lo]) => Cesium.Cartesian3.fromDegrees(lo, la));
    ds.entities.add({ polygon: { hierarchy: area, material: cyan.withAlpha(0.1) } });
    ds.entities.add({
      polyline: {
        positions: [...area, area[0]],
        width: 2,
        material: new Cesium.PolylineDashMaterialProperty({ color: cyan.withAlpha(0.8), dashLength: 10 }),
      },
    });
    const [cl, co] = circlePoints(lat, lon, coverage.range_m, 1)[0];
    ds.entities.add({
      position: Cesium.Cartesian3.fromDegrees(co, cl),
      label: {
        text: `ESTIMATE — free space, no terrain, assumed emitter\nrange ≈ ${(coverage.range_m / 1000).toFixed(1)} km (${coverage.limited_by})`,
        font: "600 12px 'IBM Plex Mono', ui-monospace, monospace",
        fillColor: cyan,
        showBackground: true,
        backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
        verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
        disableDepthTestDistance: Number.POSITIVE_INFINITY,
      },
    });
  }, [coverage, watch?.lat, watch?.lon]);

  // Live RF: the fixed 6 km watch area, with everything outside it dimmed.
  useEffect(() => {
    const ds = layers.current?.watch;
    if (!ds) return;
    ds.entities.removeAll();
    if (!watch) return;
    const ring = circlePoints(watch.lat, watch.lon, WATCH_RADIUS_M).map(([la, lo]) =>
      Cesium.Cartesian3.fromDegrees(lo, la),
    );
    const d = 4; // dim a box this many degrees around the centre, minus the circle
    const box = Cesium.Cartesian3.fromDegreesArray([
      watch.lon - d, watch.lat - d, watch.lon + d, watch.lat - d,
      watch.lon + d, watch.lat + d, watch.lon - d, watch.lat + d,
    ]);
    ds.entities.add({
      polygon: {
        hierarchy: new Cesium.PolygonHierarchy(box, [new Cesium.PolygonHierarchy(ring)]),
        material: Cesium.Color.BLACK.withAlpha(0.62),
      },
    });
    ds.entities.add({
      polyline: { positions: [...ring, ring[0]], width: 3, material: Cesium.Color.WHITE.withAlpha(0.95) },
    });
    const [nl, no] = circlePoints(watch.lat, watch.lon, WATCH_RADIUS_M, 1)[0];
    ds.entities.add({
      position: Cesium.Cartesian3.fromDegrees(no, nl),
      label: {
        text: "6 km watch area\nfixed display area — not a detection range",
        font: "600 12px 'IBM Plex Mono', ui-monospace, monospace",
        fillColor: Cesium.Color.WHITE,
        showBackground: true,
        backgroundColor: Cesium.Color.BLACK.withAlpha(0.75),
        verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
        disableDepthTestDistance: Number.POSITIVE_INFINITY,
      },
    });
    ds.entities.add({
      position: Cesium.Cartesian3.fromDegrees(watch.lon, watch.lat),
      point: { pixelSize: 9, color: Cesium.Color.fromCssColorString("#22d3ee"), outlineColor: Cesium.Color.BLACK, outlineWidth: 2 },
    });
  }, [watch?.lat, watch?.lon, ready]);

  // Layer visibility per tab and per toggle.
  useEffect(() => {
    const l = layers.current;
    if (!l) return;
    l.india.show = page === "console" && showBorder;
    l.zones.show = page === "console" && showZones;
    l.watch.show = page === "live";
    if (overlay.current) overlay.current.show = page === "live";
  }, [page, showBorder, showZones, ready]);

  // Camera: Console flies from the whole Earth to India (3 s); Live RF fits the
  // 6 km watch area, seen from straight above.
  useEffect(() => {
    const viewer = viewerRef.current;
    if (!viewer || !ready) return;
    if (page === "console") {
      viewer.camera.flyTo({ destination: INDIA_VIEW, duration: 3 });
    } else if (watch) {
      viewer.camera.flyToBoundingSphere(
        new Cesium.BoundingSphere(Cesium.Cartesian3.fromDegrees(watch.lon, watch.lat), WATCH_RADIUS_M),
        { duration: 1.5, offset: new Cesium.HeadingPitchRange(0, Cesium.Math.toRadians(-90), WATCH_RADIUS_M * 3.2) },
      );
    }
  }, [page, watch?.lat, watch?.lon, ready]);

  // After any prop-driven change above, ask Cesium for one redraw (render-on-demand).
  useEffect(() => {
    const v = viewerRef.current;
    if (v && !v.isDestroyed()) v.scene.requestRender();
  });

  return (
    <div className={`globe ${className}`}>
      <div ref={host} className="globe-canvas" />
      {page === "console" && (
        <details className="map-legend">
          <summary>Map layers {showZones && <span className="muted">· zones illustrative</span>}</summary>
          <label>
            <input type="checkbox" checked={showBorder} onChange={(e) => setShowBorder(e.target.checked)} />
            India border <span className="muted">(Natural Earth, India point of view)</span>
          </label>
          <label>
            <input type="checkbox" checked={showZones} onChange={(e) => setShowZones(e.target.checked)} />
            Zones <span className="muted">(DGCA Digital Sky terms)</span>
          </label>
          {showZones && (
            <ul>
              {(Object.keys(ZONE_STYLE) as ZoneType[]).map((t) => (
                <li key={t}>
                  <i className={`swatch swatch-${t.toLowerCase()}`} />
                  {ZONE_STYLE[t].label} <span className="muted">· {ZONE_STYLE[t].pattern}</span>
                </li>
              ))}
            </ul>
          )}
          {showZones && <p className="zone-note">{ZONE_NOTE}</p>}
        </details>
      )}
      <div className="globe-note">
        {page === "live" && watch && (
          <p className="watch-src">
            <span className="tag tag-cyan">6 km WATCH AREA</span>
            Centred on{" "}
            {watch.source === "browser"
              ? `your browser location (±${Math.round(watch.accuracy_m ?? 0)} m)`
              : `the configured sensor site (${watch.reason})`}
            : {watch.lat.toFixed(4)}°, {watch.lon.toFixed(4)}°. A fixed display area, not a detection range.
          </p>
        )}
        {page === "live" && coverage ? (
          <>
            <span className="tag tag-cyan">ESTIMATE</span>
            Dashed cyan area: free-space detection range for an assumed emitter (inputs at right,
            all illustrative). No terrain, buildings or foliage. Not a map of transmitters:
            one receiver cannot locate emitters (multi-sensor geolocation is a later phase).
          </>
        ) : simulated && showTruth ? (
          <>
            <span className="tag tag-amber">SIMULATION TRUTH — NOT RF GEOLOCATION</span>
            Amber markers are where the simulator placed each emitter (evaluation overlay).
            The RF pipeline did not compute them: one receiver cannot locate emitters
            (multi-sensor geolocation is P9).
          </>
        ) : simulated ? (
          <>
            <span className="tag tag-amber">SIMULATOR</span>
            Truth tracks are hidden. Turn on the evaluation overlay in the inspector to
            compare measurements with simulation truth.
          </>
        ) : (
          <>
            <span className="tag tag-cyan">REAL RF</span>
            The source is real or recorded RF, so there is no simulated drone. A single
            receiver cannot place transmitters on the map.
          </>
        )}
      </div>
      <div className="globe-mode">{ION_TOKEN ? "World terrain · OSM buildings" : "OSM imagery · ellipsoid"}</div>
    </div>
  );
});
