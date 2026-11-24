import { useEffect, useRef } from "react";
import * as Cesium from "cesium";
import "cesium/Build/Cesium/Widgets/widgets.css";
import type { Config, Coverage, Frame } from "../types";
import { circlePoints } from "./geo";

const ION_TOKEN = import.meta.env.VITE_CESIUM_ION_TOKEN as string | undefined;
const TRAIL_POINTS = 90; // ~9 s at 10 Hz

interface Props {
  config: Config | null;
  frame: Frame | null;
  /** Free-space coverage ESTIMATE to draw around the site (Live RF page), or null. */
  coverage?: Coverage | null;
}

/** 3D globe: sensor site, SIMULATION-TRUTH emitter markers with short trails (simulator
 *  source only), and optionally a computed coverage estimate with a 6 km ring.
 *  No ion token -> OpenStreetMap imagery on the plain ellipsoid.
 *  Token set     -> Cesium World Terrain + OSM 3D buildings. */
export function Globe({ config, frame, coverage = null }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const viewerRef = useRef<Cesium.Viewer | null>(null);
  const groundRef = useRef(0); // terrain height at the site (0 on the ellipsoid)
  type TruthMarker = { entity: Cesium.Entity; line: Cesium.Entity; trail: Cesium.Cartesian3[] };
  const truth = useRef(new Map<string, TruthMarker>()); // simulator-truth markers per emitter
  const overlay = useRef<Cesium.CustomDataSource | null>(null); // coverage, survives removeAll()
  const fittedRange = useRef(0);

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
    });
    viewer.scene.backgroundColor = Cesium.Color.BLACK;
    viewer.scene.globe.baseColor = Cesium.Color.BLACK;
    viewerRef.current = viewer;
    overlay.current = new Cesium.CustomDataSource("coverage");
    viewer.dataSources.add(overlay.current);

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
      fittedRange.current = 0;
      truth.current.clear();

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
        },
      });

      truth.current.clear(); // truth markers are created lazily per emitter

      // Keep the coverage framing if an estimate is on screen (source switch on Live RF).
      if (fittedRange.current > 0) return;
      viewer.camera.flyTo({
        destination: Cesium.Cartesian3.fromDegrees(lon, lat - 0.05, ground + 4200),
        orientation: { heading: 0, pitch: Cesium.Math.toRadians(-38), roll: 0 },
        duration: 1.5,
      });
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
    if (!viewer || !frame || !config) return;
    const tracks = frame.sim_truth_tracks ?? [];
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
            text: `SIM TRUTH · ${t.emitter_id}\nnot an RF estimate`,
            font: "600 11px 'IBM Plex Mono', ui-monospace, monospace",
            fillColor: amber,
            showBackground: true,
            backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
            pixelOffset: new Cesium.Cartesian2(0, -24),
            verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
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
  }, [frame, config]);

  // Coverage estimate: soft filled area out to the computed range, plus a dashed
  // 6 km reference ring. Deliberately plain: no crosshairs, no sectors.
  useEffect(() => {
    const viewer = viewerRef.current;
    const ds = overlay.current;
    if (!viewer || !ds) return;
    ds.entities.removeAll();
    if (!coverage) {
      fittedRange.current = 0;
      return;
    }
    const { lat, lon } = coverage.site;
    const cyan = Cesium.Color.fromCssColorString("#7dd3e8");
    const toCart = (pts: [number, number][]) =>
      pts.map(([la, lo]) => Cesium.Cartesian3.fromDegrees(lo, la));
    const area = toCart(circlePoints(lat, lon, coverage.range_m));
    const ring = toCart(circlePoints(lat, lon, coverage.reference_m));
    const labelStyle = {
      font: "600 12px 'IBM Plex Mono', ui-monospace, monospace",
      showBackground: true,
      backgroundColor: Cesium.Color.BLACK.withAlpha(0.7),
      verticalOrigin: Cesium.VerticalOrigin.BOTTOM,
      disableDepthTestDistance: Number.POSITIVE_INFINITY,
    };

    ds.entities.add({ polygon: { hierarchy: area, material: cyan.withAlpha(0.1) } });
    ds.entities.add({
      polyline: { positions: [...area, area[0]], width: 2, material: cyan.withAlpha(0.8), clampToGround: true },
    });
    ds.entities.add({
      polyline: {
        positions: [...ring, ring[0]],
        width: 2,
        clampToGround: true,
        material: new Cesium.PolylineDashMaterialProperty({ color: Cesium.Color.WHITE.withAlpha(0.85), dashLength: 14 }),
      },
    });
    const north = (r: number) => circlePoints(lat, lon, r, 1)[0];
    const [rl, ro] = north(coverage.reference_m);
    ds.entities.add({
      position: Cesium.Cartesian3.fromDegrees(ro, rl),
      label: { ...labelStyle, text: `${(coverage.reference_m / 1000).toFixed(0)} km reference ring`, fillColor: Cesium.Color.WHITE },
    });
    const [cl, co] = north(coverage.range_m);
    ds.entities.add({
      position: Cesium.Cartesian3.fromDegrees(co, cl),
      label: {
        ...labelStyle,
        text: `ESTIMATE — free space, no terrain, assumed emitter
range ≈ ${(coverage.range_m / 1000).toFixed(1)} km (${coverage.limited_by})`,
        fillColor: cyan,
        pixelOffset: new Cesium.Cartesian2(0, -4),
      },
    });

    // Re-frame the camera when the drawn range changes noticeably.
    const span = Math.max(coverage.range_m, coverage.reference_m);
    if (Math.abs(span - fittedRange.current) > 0.15 * span) {
      fittedRange.current = span;
      viewer.camera.flyToBoundingSphere(
        new Cesium.BoundingSphere(Cesium.Cartesian3.fromDegrees(lon, lat), span * 1.15),
        { duration: 1.2, offset: new Cesium.HeadingPitchRange(0, Cesium.Math.toRadians(-60), span * 2.6) },
      );
    }
  }, [coverage]);

  const simulated = (frame?.sim_truth_tracks?.length ?? 0) > 0;
  return (
    <div className="globe">
      <div ref={host} className="globe-canvas" />
      <div className="globe-note">
        {coverage ? (
          <>
            <span className="tag tag-cyan">ESTIMATE</span>
            Shaded area: free-space detection range for an assumed emitter (inputs at right,
            all illustrative). No terrain, buildings or foliage. Not a map of transmitters:
            one receiver cannot locate emitters (multi-sensor geolocation is a later phase).
          </>
        ) : simulated ? (
          <>
            <span className="tag tag-amber">SIMULATED</span>
            Amber markers are simulation truth (where the simulator placed each emitter),
            shown for orientation. They are not RF geolocation: one receiver cannot locate
            emitters (multi-sensor geolocation is a later phase).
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
}
